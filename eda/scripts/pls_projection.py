"""Phase 2 (redo) — supervised projection via PLS (Partial Least Squares).

Unlike PCA, PLS chooses projection directions to maximize covariance with
the target(s), so components are ordered by predictive relevance rather
than by variance. Fit on the in-memory train sample (already a large,
representative ~4M-row draw — PLS with <=40 components over 112 predictors
converges statistically far before needing all 211M rows; NIPALS also
needs the raw X matrix in memory to deflate at each component, which full
train would not fit in 16GB anyway), scored against a fully separate
sample (valid) to avoid optimistic in-sample correlation numbers.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression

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

    n_components = 40
    pls = PLSRegression(n_components=n_components, scale=False)
    pls.fit(x_train, y_train)

    # score components on held-out valid sample
    scores_valid = (x_valid - pls._x_mean) / pls._x_std @ pls.x_rotations_
    corr_per_component = []
    for i in range(n_components):
        s = scores_valid[:, i]
        c0 = float(np.corrcoef(s, y_valid[:, 0])[0, 1])
        c1 = float(np.corrcoef(s, y_valid[:, 1])[0, 1])
        corr_per_component.append({"corr_t0": c0, "corr_t1": c1})

    # cumulative predictive power: refit a plain linear regression on the
    # first k PLS scores (on train), evaluate R^2 / corr on valid
    from sklearn.linear_model import LinearRegression
    scores_train = (x_train - pls._x_mean) / pls._x_std @ pls.x_rotations_
    cumulative = {}
    for k in (5, 10, 20, 40):
        lr = LinearRegression().fit(scores_train[:, :k], y_train)
        pred_valid = lr.predict(scores_valid[:, :k])
        r2_t0 = float(1 - np.sum((y_valid[:, 0] - pred_valid[:, 0]) ** 2) /
                      np.sum((y_valid[:, 0] - y_valid[:, 0].mean()) ** 2))
        r2_t1 = float(1 - np.sum((y_valid[:, 1] - pred_valid[:, 1]) ** 2) /
                      np.sum((y_valid[:, 1] - y_valid[:, 1].mean()) ** 2))
        corr_t0 = float(np.corrcoef(pred_valid[:, 0], y_valid[:, 0])[0, 1])
        corr_t1 = float(np.corrcoef(pred_valid[:, 1], y_valid[:, 1])[0, 1])
        cumulative[k] = {"r2_t0": r2_t0, "r2_t1": r2_t1, "corr_t0": corr_t0, "corr_t1": corr_t1}

    np.savez(
        ARTIFACTS_DIR / "pls_model.npz",
        mean_=means, scale_=stds,
        x_mean_=pls._x_mean, x_std_=pls._x_std,
        rotations_=pls.x_rotations_,
        feature_columns=np.array(FEATURE_COLUMNS),
    )

    out = {"n_components": n_components,
           "per_component_corr_valid": corr_per_component,
           "cumulative_linreg_valid": cumulative}
    out_path = TABLES_DIR / "pls_component_correlation.json"
    out_path.write_text(json.dumps(out, indent=2))

    ranked_t0 = sorted(range(n_components), key=lambda i: -abs(corr_per_component[i]["corr_t0"]))[:10]
    ranked_t1 = sorted(range(n_components), key=lambda i: -abs(corr_per_component[i]["corr_t1"]))[:10]
    print("\nTop 10 PLS components by |corr| vs t0 (held-out valid sample):")
    for i in ranked_t0:
        c = corr_per_component[i]
        print(f"  comp{i:<3d} corr_t0={c['corr_t0']:+.4f}  corr_t1={c['corr_t1']:+.4f}")
    print("\nTop 10 PLS components by |corr| vs t1 (held-out valid sample):")
    for i in ranked_t1:
        c = corr_per_component[i]
        print(f"  comp{i:<3d} corr_t0={c['corr_t0']:+.4f}  corr_t1={c['corr_t1']:+.4f}")

    print("\nCumulative k-component linear regression, held-out valid sample:")
    for k, v in cumulative.items():
        print(f"  k={k:<3d} R2_t0={v['r2_t0']:.4f} R2_t1={v['r2_t1']:.4f} "
              f"corr_t0={v['corr_t0']:.4f} corr_t1={v['corr_t1']:.4f}")
    print(f"\nwrote {out_path} and artifacts/pls_model.npz")


if __name__ == "__main__":
    main()
