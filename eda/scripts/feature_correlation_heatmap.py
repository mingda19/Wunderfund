"""Phase 1/2 — full 112x112 raw feature correlation heatmap (redundancy
check, motivates dimensionality reduction), computed on the in-memory
sample (fast; a single streaming pass over the whole file for this would
be much slower since it needs the full covariance matrix, not just
per-column sums)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import ARTIFACTS_DIR, FIGURES_DIR, FEATURE_COLUMNS, INK, SURFACE, GRID


def main():
    df = pd.read_parquet(ARTIFACTS_DIR / "train_sample.parquet", columns=FEATURE_COLUMNS + ["need_prediction"])
    df = df[df["need_prediction"]]
    corr = df[FEATURE_COLUMNS].corr().to_numpy()

    fig, ax = plt.subplots(figsize=(13, 12), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(FEATURE_COLUMNS)))
    ax.set_yticks(range(len(FEATURE_COLUMNS)))
    ax.set_xticklabels(FEATURE_COLUMNS, fontsize=4, rotation=90, color=INK["secondary"])
    ax.set_yticklabels(FEATURE_COLUMNS, fontsize=4, color=INK["secondary"])
    ax.set_title("Raw feature correlation matrix (112x112, train sample, need_prediction rows)",
                 color=INK["primary"])
    cbar = fig.colorbar(im, ax=ax, shrink=0.7)
    cbar.ax.tick_params(colors=INK["secondary"])
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "raw_feature_correlation_matrix.png", dpi=160)
    plt.close(fig)

    # summarize redundancy: for each feature, the max |corr| with any other feature
    np.fill_diagonal(corr, 0)
    max_abs_corr = np.abs(corr).max(axis=1)
    print("Redundancy summary (max |corr| with any other raw feature):")
    print(f"  median={np.median(max_abs_corr):.3f}  mean={max_abs_corr.mean():.3f}  "
          f"frac > 0.8={(max_abs_corr > 0.8).mean():.3f}  frac > 0.95={(max_abs_corr > 0.95).mean():.3f}")
    print(f"wrote {FIGURES_DIR / 'raw_feature_correlation_matrix.png'}")


if __name__ == "__main__":
    main()
