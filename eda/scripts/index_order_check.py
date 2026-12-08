"""Phase 1 EDA — is the p<idx>/v<idx> ordering a real depth ranking, or an
arbitrary-but-fixed identifier as the docs warn?

For each column pair (i, j) within a group (e.g. i0 bid price p0..p10) we
compute P(col_i > col_j) across all sampled rows. If indices encoded a real
monotonic depth ranking, this matrix would be near-0/1 (a strict order). If
indices are an arbitrary fixed identifier with no depth meaning, entries
should cluster near 0.5 with no consistent ordering.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import ARTIFACTS_DIR, FIGURES_DIR, TABLES_DIR, SEQ_BLUE, INK, SURFACE, GRID


GROUPS = {
    "i0_bid_price": [f"i0_p{j}" for j in range(0, 11)],
    "i0_ask_price": [f"i0_p{j}" for j in range(11, 22)],
    "i0_bid_vol": [f"i0_v{j}" for j in range(0, 11)],
    "i0_ask_vol": [f"i0_v{j}" for j in range(11, 22)],
    "i1_bid_price": [f"i1_p{j}" for j in range(0, 11)],
    "i1_ask_price": [f"i1_p{j}" for j in range(11, 22)],
    "i1_bid_vol": [f"i1_v{j}" for j in range(0, 11)],
    "i1_ask_vol": [f"i1_v{j}" for j in range(11, 22)],
}


def greater_prob_matrix(df, cols):
    arr = df[cols].to_numpy(dtype=np.float64)
    n = len(cols)
    mat = np.zeros((n, n))
    for a in range(n):
        for b in range(n):
            if a == b:
                mat[a, b] = 0.5
            else:
                mat[a, b] = float(np.mean(arr[:, a] > arr[:, b]))
    return mat


def monotonic_fraction(df, cols):
    arr = df[cols].to_numpy(dtype=np.float64)
    diffs = np.diff(arr, axis=1)
    inc = np.all(diffs > 0, axis=1)
    dec = np.all(diffs < 0, axis=1)
    return float(np.mean(inc)), float(np.mean(dec))


def plot_heatmap(mat, cols, title, out_path):
    fig, ax = plt.subplots(figsize=(5.5, 5), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    im = ax.imshow(mat, cmap="RdBu_r", vmin=0, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels([c.split("_")[-1] for c in cols], color=INK["secondary"], fontsize=8)
    ax.set_yticklabels([c.split("_")[-1] for c in cols], color=INK["secondary"], fontsize=8)
    ax.set_title(f"P(row col > col) — {title}", color=INK["primary"], fontsize=11)
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.ax.tick_params(colors=INK["secondary"])
    for spine in ax.spines.values():
        spine.set_color(GRID)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="valid_sample")
    args = ap.parse_args()

    path = ARTIFACTS_DIR / f"{args.sample}.parquet"
    df = pd.read_parquet(path)
    df = df[df["need_prediction"]]

    summary = {}
    for gname, cols in GROUPS.items():
        mat = greater_prob_matrix(df, cols)
        inc, dec = monotonic_fraction(df, cols)
        # how far off-diagonal-adjacent entries are from 0.5 on average
        off_diag = mat[~np.eye(mat.shape[0], dtype=bool)]
        mean_dev_from_half = float(np.mean(np.abs(off_diag - 0.5)))
        summary[gname] = {
            "monotonic_increasing_frac": inc,
            "monotonic_decreasing_frac": dec,
            "mean_abs_dev_from_half": mean_dev_from_half,
        }
        plot_heatmap(mat, cols, gname, FIGURES_DIR / f"index_order_{gname}.png")

    out_path = TABLES_DIR / "index_order_check.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"\nwrote {out_path} and heatmaps to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
