"""Phase 1 EDA — distribution and correlation plots."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (ARTIFACTS_DIR, FIGURES_DIR, TABLES_DIR, FEATURE_GROUPS,
                     CATEGORICAL, DIVERGING, INK, SURFACE, GRID)

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK["secondary"],
    "xtick.color": INK["secondary"], "ytick.color": INK["secondary"],
    "text.color": INK["primary"], "font.size": 9,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
})


def plot_target_distributions(sample):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, col in zip(axes[:2], ["t0", "t1"]):
        vals = sample[col].to_numpy()
        ax.hist(vals, bins=200, range=(-4, 4), color=CATEGORICAL[0], alpha=0.85)
        for x in (-2, 2):
            ax.axvline(x, color=DIVERGING["neg"], linestyle="--", linewidth=1)
        ax.set_title(f"{col} distribution (scored rows)", color=INK["primary"])
        ax.set_xlabel(col)
        ax.set_ylabel("count")
    ax = axes[2]
    w = np.abs(sample[["t0", "t1"]].to_numpy()).clip(0, 2)
    ax.hist(w[:, 0], bins=100, range=(0, 2), color=CATEGORICAL[0], alpha=0.6, label="|t0|")
    ax.hist(w[:, 1], bins=100, range=(0, 2), color=CATEGORICAL[1], alpha=0.6, label="|t1|")
    ax.set_title("WP metric weights |clip(t,-2,2)|", color=INK["primary"])
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "target_distributions.png", dpi=130)
    plt.close(fig)


def plot_correlation_bars():
    stats = json.loads((TABLES_DIR / "valid_full_stats.json").read_text())
    corr = stats["correlation_need_prediction_rows"]
    for target in ("corr_t0", "corr_t1"):
        rows = sorted(corr.items(), key=lambda kv: -abs(kv[1][target]))[:25]
        names = [r[0] for r in rows][::-1]
        vals = [r[1][target] for r in rows][::-1]
        colors = [DIVERGING["pos"] if v >= 0 else DIVERGING["neg"] for v in vals]
        fig, ax = plt.subplots(figsize=(6, 7))
        ax.barh(names, vals, color=colors)
        ax.axvline(0, color=INK["muted"], linewidth=0.8)
        ax.set_title(f"Top |correlation| features vs {target[-2:]} "
                     f"(full valid, {stats['n_corr_rows']:,} rows)", color=INK["primary"])
        ax.set_xlabel("Pearson correlation")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / f"top_correlation_{target[-2:]}.png", dpi=130)
        plt.close(fig)


def plot_group_boxplots(sample):
    groups_to_show = ["i0_bid_price", "i0_ask_price", "i0_bid_vol", "i0_ask_vol",
                       "i0_trade_price", "i0_trade_vol", "additional"]
    fig, axes = plt.subplots(4, 2, figsize=(11, 14))
    axes = axes.ravel()
    for ax, gname in zip(axes, groups_to_show):
        cols = FEATURE_GROUPS[gname]
        data = [sample[c].to_numpy() for c in cols]
        bp = ax.boxplot(data, labels=[c.split("_")[-1] for c in cols], showfliers=False,
                         patch_artist=True)
        for box in bp["boxes"]:
            box.set(facecolor=CATEGORICAL[0], alpha=0.5, edgecolor=INK["secondary"])
        for med in bp["medians"]:
            med.set(color=DIVERGING["neg"])
        ax.set_title(gname, color=INK["primary"], fontsize=10)
        ax.tick_params(axis="x", labelsize=7, rotation=45)
    axes[-1].axis("off")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_group_boxplots.png", dpi=130)
    plt.close(fig)


def plot_example_sequence(sample):
    canon = json.loads((ARTIFACTS_DIR / "canonical_order.json").read_text())
    bid_cols = canon["i0_bid_price"]["order_low_to_high_mean"]
    ask_cols = canon["i0_ask_price"]["order_low_to_high_mean"]
    # highest-mean bid column ~ best bid; lowest-mean ask column ~ best ask
    best_bid_col, best_ask_col = bid_cols[-1], ask_cols[0]

    seq_id = sample["seq_ix"].iloc[0]
    seq = sample[sample["seq_ix"] == seq_id].sort_values("step_in_seq")
    seq = seq[seq["need_prediction"]]

    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    ax = axes[0]
    ax.plot(seq["step_in_seq"], seq[best_bid_col], color=DIVERGING["pos"],
            linewidth=1, label=f"best bid ({best_bid_col})")
    ax.plot(seq["step_in_seq"], seq[best_ask_col], color=DIVERGING["neg"],
            linewidth=1, label=f"best ask ({best_ask_col})")
    ax.set_title(f"Reconstructed best bid/ask via canonical order — seq {seq_id}",
                 color=INK["primary"])
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    ax.plot(seq["step_in_seq"], seq["t0"], color=CATEGORICAL[0], linewidth=1, label="t0")
    ax.plot(seq["step_in_seq"], seq["t1"], color=CATEGORICAL[1], linewidth=1, label="t1")
    ax.set_xlabel("step_in_seq")
    ax.set_title("targets", color=INK["primary"])
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "example_sequence_reconstructed_bbo.png", dpi=130)
    plt.close(fig)


def main():
    sample = pd.read_parquet(ARTIFACTS_DIR / "valid_sample.parquet")
    sample = sample[sample["need_prediction"]]
    plot_target_distributions(sample)
    plot_correlation_bars()
    plot_group_boxplots(sample)
    plot_example_sequence(sample)
    print(f"wrote figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
