"""Phase 5 — ensemble weight search: run TCN and LightGBM together in a
single pass over the held-out valid sequences (avoids re-reading the
parquet file or re-running either model once per candidate blend weight),
cache both models' raw predictions + targets + scoring mask per sequence,
then grid-search a per-target blend weight

    pred_ensemble[target] = alpha[target] * pred_tcn[target]
                             + (1 - alpha[target]) * pred_lgbm[target]

against the actual WP metric (BlockAccumulator from utils.py — the same
machinery the competition itself uses), not a correlation proxy. Alpha is
searched independently for t0 and t1 since TCN and LightGBM showed very
different relative strength on the two targets in the Phase 3 bake-off.

Held out from both models' own training/early-stopping, same convention
as run_bakeoff_eval.py: sequences 30-79 of valid_sample.parquet. The blend
weights are searched on these same sequences, so the best-blend score is
optimistic relative to a truly held-out set.
"""
from __future__ import annotations

import json

import numpy as np
import pyarrow.parquet as pq

from common import ARTIFACTS_DIR, TABLES_DIR
from eval_harness import DataPoint, BlockAccumulator, FEATURE_COLUMNS, TARGET_COLUMNS, SEQUENCE_LENGTH

from lightgbm_predict_model import LightGBMPredictionModel
from tcn_predict_model import TCNPredictionModel

EVAL_GROUPS = range(30, 80)


def collect_predictions(dataset_path, group_indices):
    tcn = TCNPredictionModel()
    lgbm = LightGBMPredictionModel()

    pf = pq.ParquetFile(dataset_path)
    columns = ["seq_ix", "step_in_seq", "need_prediction", "is_scored", *FEATURE_COLUMNS, *TARGET_COLUMNS]

    all_pred_tcn, all_pred_lgbm, all_targets, all_mask = [], [], [], []

    for k, gi in enumerate(group_indices):
        table = pf.read_row_group(gi, columns=columns)
        seq_ix = int(table["seq_ix"][0].as_py())
        need = table["need_prediction"].to_numpy().astype(bool)
        is_scored = table["is_scored"].to_numpy().astype(bool)
        features = np.column_stack([table[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
        targets = np.column_stack([table[c].to_numpy() for c in TARGET_COLUMNS]).astype(np.float32)

        pred_tcn = np.full((SEQUENCE_LENGTH, 2), np.nan, dtype=np.float32)
        pred_lgbm = np.full((SEQUENCE_LENGTH, 2), np.nan, dtype=np.float32)
        for step in range(SEQUENCE_LENGTH):
            point = DataPoint(seq_ix, step, bool(need[step]), features[step])
            v_tcn = tcn.predict(point)
            v_lgbm = lgbm.predict(point)
            if need[step]:
                pred_tcn[step] = v_tcn
                pred_lgbm[step] = v_lgbm

        all_pred_tcn.append(pred_tcn)
        all_pred_lgbm.append(pred_lgbm)
        all_targets.append(targets)
        all_mask.append(is_scored & need)

        if (k + 1) % 10 == 0:
            print(f"  [{k+1}] sequences collected", flush=True)

    return all_pred_tcn, all_pred_lgbm, all_targets, all_mask


def score_blend(preds_tcn, preds_lgbm, targets, masks, alpha):
    """alpha: (2,) blend weight per target — pred = alpha*tcn + (1-alpha)*lgbm."""
    acc = BlockAccumulator()
    for p_tcn, p_lgbm, y, m in zip(preds_tcn, preds_lgbm, targets, masks):
        blend = alpha * p_tcn + (1 - alpha) * p_lgbm
        # fill unneeded warm-up rows with 0 (finite, unused by mask) to satisfy validate
        blend = np.nan_to_num(blend, nan=0.0)
        acc.add(y, blend, m)
    return acc.result()


def main():
    print("collecting predictions from both models (single pass)...")
    preds_tcn, preds_lgbm, targets, masks = collect_predictions(
        ARTIFACTS_DIR / "valid_sample.parquet", EVAL_GROUPS)

    alphas = np.round(np.arange(0.0, 1.01, 0.05), 2)
    grid = []
    for a0 in alphas:
        for a1 in alphas:
            res = score_blend(preds_tcn, preds_lgbm, targets, masks, np.array([a0, a1]))
            grid.append((a0, a1, res["t0"], res["t1"], res["weighted_pearson"]))

    grid.sort(key=lambda r: -r[4])
    print("\nTop 10 (alpha_t0, alpha_t1, wp_t0, wp_t1, WP):")
    for row in grid[:10]:
        print(f"  a0={row[0]:.2f} a1={row[1]:.2f}  t0={row[2]:.4f}  t1={row[3]:.4f}  WP={row[4]:.4f}")

    best_a0, best_a1, best_t0, best_t1, best_wp = grid[0]

    # reference: pure TCN (alpha=1) and pure LightGBM (alpha=0)
    pure_tcn = score_blend(preds_tcn, preds_lgbm, targets, masks, np.array([1.0, 1.0]))
    pure_lgbm = score_blend(preds_tcn, preds_lgbm, targets, masks, np.array([0.0, 0.0]))
    print(f"\npure TCN:     WP={pure_tcn['weighted_pearson']:.4f} (t0={pure_tcn['t0']:.4f} t1={pure_tcn['t1']:.4f})")
    print(f"pure LightGBM: WP={pure_lgbm['weighted_pearson']:.4f} (t0={pure_lgbm['t0']:.4f} t1={pure_lgbm['t1']:.4f})")
    print(f"best blend:    WP={best_wp:.4f} (t0={best_t0:.4f} t1={best_t1:.4f})  alpha_t0={best_a0} alpha_t1={best_a1}")

    out = {
        "eval_groups": [EVAL_GROUPS.start, EVAL_GROUPS.stop],
        "pure_tcn": pure_tcn, "pure_lgbm": pure_lgbm,
        "best_alpha_t0": float(best_a0), "best_alpha_t1": float(best_a1),
        "best_blend": {"t0": float(best_t0), "t1": float(best_t1), "weighted_pearson": float(best_wp)},
        "full_grid_top30": [{"alpha_t0": float(a0), "alpha_t1": float(a1), "t0": float(t0),
                              "t1": float(t1), "weighted_pearson": float(wp)}
                             for a0, a1, t0, t1, wp in grid[:30]],
    }
    out_path = TABLES_DIR / "ensemble_search.json"
    out_path.write_text(json.dumps(out, indent=2, default=float))
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
