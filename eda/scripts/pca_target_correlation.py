"""Phase 2 — apply the fitted PCA projection to the sample and correlate
components with t0/t1, for direct comparison against domain_features.py's
hand-crafted compressed features at similar dimensionality."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common import ARTIFACTS_DIR, TABLES_DIR, FEATURE_COLUMNS


def main():
    pca = np.load(ARTIFACTS_DIR / "pca_model.npz")
    mean_, scale_, components_ = pca["mean_"], pca["scale_"], pca["components_"]
    evr = pca["explained_variance_ratio_"]

    df = pd.read_parquet(ARTIFACTS_DIR / "valid_sample.parquet")
    df = df[df["need_prediction"]].reset_index(drop=True)
    x = df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    x = (x - mean_) / scale_
    scores = x @ components_.T  # (rows, n_components)

    t0 = df["t0"].to_numpy(dtype=np.float64)
    t1 = df["t1"].to_numpy(dtype=np.float64)

    corr = {}
    for i in range(scores.shape[1]):
        s = scores[:, i]
        corr[f"pc{i}"] = {
            "explained_variance_ratio": float(evr[i]),
            "corr_t0": float(np.corrcoef(s, t0)[0, 1]),
            "corr_t1": float(np.corrcoef(s, t1)[0, 1]),
        }

    out_path = TABLES_DIR / "pca_component_correlation.json"
    out_path.write_text(json.dumps(corr, indent=2))

    print(f"cumulative explained variance: "
          f"5={evr[:5].sum():.3f} 10={evr[:10].sum():.3f} "
          f"20={evr[:20].sum():.3f} 40={evr[:40].sum():.3f}\n")
    ranked_t0 = sorted(corr.items(), key=lambda kv: -abs(kv[1]["corr_t0"]))[:10]
    ranked_t1 = sorted(corr.items(), key=lambda kv: -abs(kv[1]["corr_t1"]))[:10]
    print("Top 10 PCA components by |corr| vs t0:")
    for name, c in ranked_t0:
        print(f"  {name:5s} EVR={c['explained_variance_ratio']:.4f}  "
              f"corr_t0={c['corr_t0']:+.4f}  corr_t1={c['corr_t1']:+.4f}")
    print("\nTop 10 PCA components by |corr| vs t1:")
    for name, c in ranked_t1:
        print(f"  {name:5s} EVR={c['explained_variance_ratio']:.4f}  "
              f"corr_t0={c['corr_t0']:+.4f}  corr_t1={c['corr_t1']:+.4f}")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
