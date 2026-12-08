"""Phase 2 — statistical baseline factor model: streaming IncrementalPCA over
the full train set (out-of-core; the file doesn't fit in 16GB RAM).

Standardizes features using the mean/std in valid_full_stats.json
(streaming_stats.py output, computed on need_prediction rows), then fits
IncrementalPCA row-group by
row-group. Saves the fitted mean/scale/components so any downstream model
can apply the same linear projection cheaply at inference time (a single
mat-vec, well within the CPU budget regardless of which model consumes it).
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pyarrow.parquet as pq
from sklearn.decomposition import IncrementalPCA

from common import (FEATURE_COLUMNS, TRAIN_PATH, VALID_PATH, TABLES_DIR,
                     ARTIFACTS_DIR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", choices=["train", "valid"], default="train")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--max-groups", type=int, default=None)
    ap.add_argument("--n-components", type=int, default=40)
    args = ap.parse_args()

    stats = json.loads((TABLES_DIR / "valid_full_stats.json").read_text())
    means = np.array([stats["stats_need_prediction_rows"][c]["mean"] for c in FEATURE_COLUMNS])
    stds = np.array([stats["stats_need_prediction_rows"][c]["std"] for c in FEATURE_COLUMNS])
    stds = np.where(stds < 1e-8, 1.0, stds)

    path = TRAIN_PATH if args.file == "train" else VALID_PATH
    pf = pq.ParquetFile(path)
    n_groups = pf.num_row_groups
    group_idxs = list(range(0, n_groups, args.stride))
    if args.max_groups is not None:
        group_idxs = group_idxs[: args.max_groups]

    ipca = IncrementalPCA(n_components=args.n_components, batch_size=None)
    columns = FEATURE_COLUMNS + ["need_prediction"]

    t_start = time.time()
    for k, gi in enumerate(group_idxs):
        table = pf.read_row_group(gi, columns=columns)
        feat = np.column_stack([table.column(c).to_numpy(zero_copy_only=False)
                                 for c in FEATURE_COLUMNS]).astype(np.float64)
        need_pred = table.column("need_prediction").to_numpy(zero_copy_only=False).astype(bool)
        feat = feat[need_pred]
        feat = (feat - means) / stds
        ipca.partial_fit(feat)

        if (k + 1) % 200 == 0 or (k + 1) == len(group_idxs):
            elapsed = time.time() - t_start
            rate = (k + 1) / elapsed
            eta = (len(group_idxs) - (k + 1)) / rate if rate > 0 else float("nan")
            print(f"[pca:{args.file}] {k+1}/{len(group_idxs)} groups "
                  f"({elapsed:.1f}s elapsed, ETA {eta:.1f}s)", flush=True)

    np.savez(
        ARTIFACTS_DIR / "pca_model.npz",
        mean_=means, scale_=stds,
        components_=ipca.components_,
        explained_variance_=ipca.explained_variance_,
        explained_variance_ratio_=ipca.explained_variance_ratio_,
        feature_columns=np.array(FEATURE_COLUMNS),
    )
    evr = ipca.explained_variance_ratio_
    print(f"\nn_components={args.n_components}  cumulative EVR at "
          f"[5,10,20,40]: "
          f"{[round(float(np.sum(evr[:k])),4) for k in (5,10,20,40) if k<=len(evr)]}")
    print("wrote artifacts/pca_model.npz")


if __name__ == "__main__":
    main()
