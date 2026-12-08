"""Phase 2 (redo) — Lasso-based feature selection.

Uses MultiTaskLasso (L2,1 penalty) so a feature is either kept or dropped
for *both* targets jointly, rather than getting an independent (and
harder to interpret) sparsity pattern per target. Alpha is chosen by
sweeping a grid and picking the value that maximizes mean |corr| with
t0/t1 on the valid sample. Because that same sample is used to pick alpha,
the correlations reported for the chosen alpha are optimistic; the
selection is not nested inside a separate holdout.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import MultiTaskLasso

from common import ARTIFACTS_DIR, TABLES_DIR, FEATURE_COLUMNS


def load_xy(path, means, stds):
    df = pd.read_parquet(path)
    df = df[df["need_prediction"]].reset_index(drop=True)
    x = df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    x = (x - means) / stds
    y = df[["t0", "t1"]].to_numpy(dtype=np.float64)
    return x, y


def main():
    stats = json.loads((TABLES_DIR / "train_full_stats.json").read_text())
    means = np.array([stats["stats_need_prediction_rows"][c]["mean"] for c in FEATURE_COLUMNS])
    stds = np.array([stats["stats_need_prediction_rows"][c]["std"] for c in FEATURE_COLUMNS])
    stds = np.where(stds < 1e-8, 1.0, stds)

    x_train, y_train = load_xy(ARTIFACTS_DIR / "train_sample.parquet", means, stds)
    x_valid, y_valid = load_xy(ARTIFACTS_DIR / "valid_sample.parquet", means, stds)
    print(f"train_sample rows={x_train.shape[0]:,}  valid_sample rows={x_valid.shape[0]:,}")

    alphas = np.logspace(-4, -0.5, 12)
    results = []
    best = None
    for alpha in alphas:
        model = MultiTaskLasso(alpha=alpha, max_iter=2000)
        model.fit(x_train, y_train)
        pred = model.predict(x_valid)
        n_active = int(np.sum(np.any(model.coef_ != 0, axis=0)))
        corr0 = float(np.corrcoef(pred[:, 0], y_valid[:, 0])[0, 1]) if pred[:, 0].std() > 0 else 0.0
        corr1 = float(np.corrcoef(pred[:, 1], y_valid[:, 1])[0, 1]) if pred[:, 1].std() > 0 else 0.0
        mean_corr = (abs(corr0) + abs(corr1)) / 2
        r2_0 = float(1 - np.sum((y_valid[:, 0] - pred[:, 0]) ** 2) /
                     np.sum((y_valid[:, 0] - y_valid[:, 0].mean()) ** 2))
        r2_1 = float(1 - np.sum((y_valid[:, 1] - pred[:, 1]) ** 2) /
                     np.sum((y_valid[:, 1] - y_valid[:, 1].mean()) ** 2))
        row = {"alpha": float(alpha), "n_active_features": n_active,
               "corr_t0": corr0, "corr_t1": corr1, "mean_abs_corr": mean_corr,
               "r2_t0": r2_0, "r2_t1": r2_1}
        results.append(row)
        print(f"  alpha={alpha:.5f}  n_active={n_active:3d}  "
              f"corr_t0={corr0:+.4f}  corr_t1={corr1:+.4f}  r2_t0={r2_0:+.4f}  r2_t1={r2_1:+.4f}")
        if best is None or mean_corr > best[1]:
            best = (model, mean_corr, alpha, n_active)

    best_model, best_score, best_alpha, best_n_active = best
    active_mask = np.any(best_model.coef_ != 0, axis=0)
    active_features = [FEATURE_COLUMNS[i] for i in range(len(FEATURE_COLUMNS)) if active_mask[i]]
    coefs = {
        FEATURE_COLUMNS[i]: {"coef_t0": float(best_model.coef_[0, i]),
                              "coef_t1": float(best_model.coef_[1, i])}
        for i in range(len(FEATURE_COLUMNS)) if active_mask[i]
    }

    np.savez(ARTIFACTS_DIR / "lasso_model.npz",
             mean_=means, scale_=stds, coef_=best_model.coef_, intercept_=best_model.intercept_,
             alpha=best_alpha, feature_columns=np.array(FEATURE_COLUMNS))

    out = {"alpha_sweep": results, "best_alpha": float(best_alpha),
           "best_n_active_features": best_n_active, "active_feature_coefs": coefs}
    out_path = TABLES_DIR / "lasso_feature_selection.json"
    out_path.write_text(json.dumps(out, indent=2))

    ranked = sorted(coefs.items(), key=lambda kv: -(abs(kv[1]["coef_t0"]) + abs(kv[1]["coef_t1"])))
    print(f"\nBest alpha={best_alpha:.5f}  active features={best_n_active}/112  "
          f"mean|corr| on valid={best_score:.4f}")
    print("\nActive features ranked by |coef_t0|+|coef_t1|:")
    for name, c in ranked:
        print(f"  {name:10s} coef_t0={c['coef_t0']:+.4f}  coef_t1={c['coef_t1']:+.4f}")
    print(f"\nwrote {out_path} and artifacts/lasso_model.npz")


if __name__ == "__main__":
    main()
