"""Phase 1 EDA — single-pass streaming statistics over a full parquet file.

Each Parquet row group is exactly one 20,000-row sequence, so we iterate
row groups instead of loading the whole file. For every feature (+ t0, t1
when present) we accumulate count / NaN / Inf / min / max / sum / sumsq over
*all* rows and, separately, over rows with need_prediction == True (the rows
that matter for correlation with the targets). Correlation to t0/t1 is also
accumulated in a single pass via running sum(x*y).

Usage:
    python streaming_stats.py --file train --max-groups 500 --out train_sample
    python streaming_stats.py --file valid --out valid_full
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pyarrow.parquet as pq

from common import (FEATURE_COLUMNS, TARGET_COLUMNS, TRAIN_PATH, VALID_PATH,
                     TABLES_DIR)

ALL_STAT_COLS = FEATURE_COLUMNS  # targets handled separately below


class RunningStats:
    """Accumulates count/nan/inf/min/max/sum/sumsq per column, float64."""

    def __init__(self, n_cols):
        self.n_cols = n_cols
        self.count = np.zeros(n_cols, dtype=np.int64)
        self.nan_count = np.zeros(n_cols, dtype=np.int64)
        self.inf_count = np.zeros(n_cols, dtype=np.int64)
        self.min = np.full(n_cols, np.inf, dtype=np.float64)
        self.max = np.full(n_cols, -np.inf, dtype=np.float64)
        self.sum = np.zeros(n_cols, dtype=np.float64)
        self.sumsq = np.zeros(n_cols, dtype=np.float64)

    def update(self, arr):
        # arr: (rows, n_cols) float32/float64
        nan_mask = np.isnan(arr)
        inf_mask = np.isinf(arr)
        finite_mask = ~(nan_mask | inf_mask)
        self.nan_count += nan_mask.sum(axis=0)
        self.inf_count += inf_mask.sum(axis=0)
        self.count += finite_mask.sum(axis=0)
        arr64 = arr.astype(np.float64)
        safe = np.where(finite_mask, arr64, 0.0)
        self.sum += safe.sum(axis=0)
        self.sumsq += (safe * safe).sum(axis=0)
        masked_for_min = np.where(finite_mask, arr64, np.inf)
        masked_for_max = np.where(finite_mask, arr64, -np.inf)
        self.min = np.minimum(self.min, masked_for_min.min(axis=0))
        self.max = np.maximum(self.max, masked_for_max.max(axis=0))

    def finalize(self, names):
        mean = np.divide(self.sum, self.count, out=np.zeros_like(self.sum),
                          where=self.count > 0)
        var = np.divide(self.sumsq, self.count, out=np.zeros_like(self.sum),
                         where=self.count > 0) - mean ** 2
        var = np.clip(var, 0, None)
        std = np.sqrt(var)
        out = {}
        for i, name in enumerate(names):
            out[name] = dict(
                count=int(self.count[i]), nan_count=int(self.nan_count[i]),
                inf_count=int(self.inf_count[i]),
                min=float(self.min[i]) if np.isfinite(self.min[i]) else None,
                max=float(self.max[i]) if np.isfinite(self.max[i]) else None,
                mean=float(mean[i]), std=float(std[i]),
            )
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", choices=["train", "valid"], required=True)
    ap.add_argument("--max-groups", type=int, default=None,
                     help="cap number of row groups processed (for quick tests)")
    ap.add_argument("--stride", type=int, default=1,
                     help="process every Nth row group (systematic sampling)")
    ap.add_argument("--out", required=True, help="output basename (no ext)")
    args = ap.parse_args()

    path = TRAIN_PATH if args.file == "train" else VALID_PATH
    pf = pq.ParquetFile(path)
    n_groups = pf.num_row_groups
    group_idxs = list(range(0, n_groups, args.stride))
    if args.max_groups is not None:
        group_idxs = group_idxs[: args.max_groups]

    has_targets = True  # both train and valid carry t0, t1
    columns = list(FEATURE_COLUMNS) + TARGET_COLUMNS + ["need_prediction", "step_in_seq"]

    n_feat = len(FEATURE_COLUMNS)
    stats_all = RunningStats(n_feat + 2)          # features + t0,t1, all rows
    stats_pred = RunningStats(n_feat + 2)          # same, need_prediction rows only

    # correlation accumulators (need_prediction rows only): sum(x*t0), sum(x*t1)
    sum_x_t0 = np.zeros(n_feat, dtype=np.float64)
    sum_x_t1 = np.zeros(n_feat, dtype=np.float64)
    n_corr_rows = 0

    stat_names = FEATURE_COLUMNS + TARGET_COLUMNS

    t_start = time.time()
    for k, gi in enumerate(group_idxs):
        table = pf.read_row_group(gi, columns=columns)
        feat = np.column_stack([table.column(c).to_numpy(zero_copy_only=False)
                                 for c in FEATURE_COLUMNS]).astype(np.float32)
        t0 = table.column("t0").to_numpy(zero_copy_only=False).astype(np.float32)
        t1 = table.column("t1").to_numpy(zero_copy_only=False).astype(np.float32)
        need_pred = table.column("need_prediction").to_numpy(zero_copy_only=False).astype(bool)

        full = np.column_stack([feat, t0, t1])
        stats_all.update(full)

        pred_full = full[need_pred]
        stats_pred.update(pred_full)

        fx = feat[need_pred].astype(np.float64)
        fy0 = t0[need_pred].astype(np.float64)
        fy1 = t1[need_pred].astype(np.float64)
        finite_rows = np.isfinite(fx).all(axis=1) & np.isfinite(fy0) & np.isfinite(fy1)
        fx, fy0, fy1 = fx[finite_rows], fy0[finite_rows], fy1[finite_rows]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            sum_x_t0 += np.einsum("rc,r->c", fx, fy0)
            sum_x_t1 += np.einsum("rc,r->c", fx, fy1)
        n_corr_rows += fx.shape[0]

        if (k + 1) % 200 == 0 or (k + 1) == len(group_idxs):
            elapsed = time.time() - t_start
            rate = (k + 1) / elapsed
            eta = (len(group_idxs) - (k + 1)) / rate if rate > 0 else float("nan")
            print(f"[{args.file}] {k+1}/{len(group_idxs)} groups "
                  f"({elapsed:.1f}s elapsed, {rate:.2f} groups/s, ETA {eta:.1f}s)",
                  flush=True)

    result_all = stats_all.finalize(stat_names)
    result_pred = stats_pred.finalize(stat_names)

    # correlation of each feature to t0/t1 over need_prediction rows
    feat_stats_pred = {name: result_pred[name] for name in FEATURE_COLUMNS}
    mean_x = np.array([feat_stats_pred[n]["mean"] for n in FEATURE_COLUMNS])
    std_x = np.array([feat_stats_pred[n]["std"] for n in FEATURE_COLUMNS])
    mean_t0 = result_pred["t0"]["mean"]
    std_t0 = result_pred["t0"]["std"]
    mean_t1 = result_pred["t1"]["mean"]
    std_t1 = result_pred["t1"]["std"]

    cov_x_t0 = sum_x_t0 / n_corr_rows - mean_x * mean_t0
    cov_x_t1 = sum_x_t1 / n_corr_rows - mean_x * mean_t1
    with np.errstate(invalid="ignore", divide="ignore"):
        corr_t0 = cov_x_t0 / (std_x * std_t0)
        corr_t1 = cov_x_t1 / (std_x * std_t1)
    corr_t0 = np.nan_to_num(corr_t0, nan=0.0)
    corr_t1 = np.nan_to_num(corr_t1, nan=0.0)

    correlations = {
        name: {"corr_t0": float(corr_t0[i]), "corr_t1": float(corr_t1[i])}
        for i, name in enumerate(FEATURE_COLUMNS)
    }

    output = {
        "file": args.file,
        "n_row_groups_total": n_groups,
        "n_row_groups_processed": len(group_idxs),
        "stride": args.stride,
        "n_corr_rows": int(n_corr_rows),
        "elapsed_sec": time.time() - t_start,
        "stats_all_rows": result_all,
        "stats_need_prediction_rows": result_pred,
        "correlation_need_prediction_rows": correlations,
    }

    out_path = TABLES_DIR / f"{args.out}.json"
    out_path.write_text(json.dumps(output, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
