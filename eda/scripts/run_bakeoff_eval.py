"""Phase 3 — head-to-head WP evaluation: TCN vs LightGBM, using the actual
competition scorer machinery (BlockAccumulator / weighted_pearson) via
eval_harness.py, on valid sequences held out from both models' own
training/early-stopping (which used valid_sample sequences [0:30]) —
here we score sequences [30:80] instead, so the number is an honest
out-of-sample estimate, not a validation-set-reuse artifact.
"""
from __future__ import annotations

import json

from common import ARTIFACTS_DIR, TABLES_DIR
from eval_harness import evaluate_model, project_to_full_test_budget
from lightgbm_predict_model import LightGBMPredictionModel
from tcn_predict_model import TCNPredictionModel

EVAL_GROUPS = range(30, 80)  # 50 held-out valid sequences


def main():
    results = {}

    print("=== LightGBM ===")
    model = LightGBMPredictionModel()
    res = evaluate_model(model, ARTIFACTS_DIR / "valid_sample.parquet", group_indices=EVAL_GROUPS)
    print(json.dumps({k: v for k, v in res.items() if k not in ("aggregation",)}, indent=2))
    budget = project_to_full_test_budget(res["avg_predict_latency_us"])
    print(f"latency projection to ~1873-sequence test set: "
          f"{budget['projected_total_min']:.1f} min (budget 60 min, "
          f"fits={budget['fits_budget']})")
    results["lightgbm"] = {**res, "budget_projection": budget}

    print("\n=== TCN ===")
    model = TCNPredictionModel()
    res = evaluate_model(model, ARTIFACTS_DIR / "valid_sample.parquet", group_indices=EVAL_GROUPS)
    print(json.dumps({k: v for k, v in res.items() if k not in ("aggregation",)}, indent=2))
    budget = project_to_full_test_budget(res["avg_predict_latency_us"])
    print(f"latency projection to ~1873-sequence test set: "
          f"{budget['projected_total_min']:.1f} min (budget 60 min, "
          f"fits={budget['fits_budget']})")
    results["tcn"] = {**res, "budget_projection": budget}

    out_path = TABLES_DIR / "phase3_bakeoff_results.json"
    out_path.write_text(json.dumps(results, indent=2, default=float))
    print(f"\nwrote {out_path}")

    print("\n=== Summary ===")
    for name in ("lightgbm", "tcn"):
        r = results[name]
        print(f"{name:10s} WP={r['weighted_pearson']:.4f}  t0={r['t0']:.4f}  t1={r['t1']:.4f}  "
              f"latency={r['avg_predict_latency_us']:.1f}us/row  "
              f"projected_full_test={r['budget_projection']['projected_total_min']:.1f}min")


if __name__ == "__main__":
    main()
