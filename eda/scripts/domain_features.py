"""Phase 2 — domain-informed compressed features, built from the recovered
canonical depth order (price groups) and order-invariant aggregates (volume
and trade groups, where the mean-sort order proved unreliable — see
canonical_order.py output).

This is the "factor model" alternative to raw PCA: instead of a purely
statistical projection, we use the market-microstructure structure we
recovered (best/worst quote, spread, mid, ladder range) plus safe aggregates.
Output: correlation of each compressed feature to t0/t1, for comparison
against PCA components at similar dimensionality (see factor_pca.py).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common import ARTIFACTS_DIR, TABLES_DIR, FEATURE_GROUPS


def price_ladder_features(df, group_order, label):
    cols = group_order
    arr = df[cols].to_numpy(dtype=np.float64)
    extreme_high = arr[:, -1]   # highest-global-mean column
    extreme_low = arr[:, 0]     # lowest-global-mean column
    feats = {
        f"{label}_extreme_high": extreme_high,
        f"{label}_extreme_low": extreme_low,
        f"{label}_range": extreme_high - extreme_low,
        f"{label}_mean": arr.mean(axis=1),
        f"{label}_std": arr.std(axis=1),
    }
    return feats


def aggregate_features(df, cols, label):
    arr = df[cols].to_numpy(dtype=np.float64)
    return {
        f"{label}_sum": arr.sum(axis=1),
        f"{label}_mean": arr.mean(axis=1),
        f"{label}_std": arr.std(axis=1),
        f"{label}_max": arr.max(axis=1),
    }


def build_features(df, canon):
    feats = {}
    for inst in ("i0", "i1"):
        for side in ("bid_price", "ask_price"):
            gname = f"{inst}_{side}"
            order = canon[gname]["order_low_to_high_mean"]
            feats.update(price_ladder_features(df, order, gname))
        for side in ("bid_vol", "ask_vol"):
            gname = f"{inst}_{side}"
            feats.update(aggregate_features(df, FEATURE_GROUPS[gname], gname))
        feats.update(aggregate_features(df, FEATURE_GROUPS[f"{inst}_trade_price"],
                                         f"{inst}_trade_price"))
        feats.update(aggregate_features(df, FEATURE_GROUPS[f"{inst}_trade_vol"],
                                         f"{inst}_trade_vol"))

    for a in FEATURE_GROUPS["additional"]:
        feats[a] = df[a].to_numpy(dtype=np.float64)

    # cross features: spread/mid per instrument, cross-instrument mid gap
    for inst in ("i0", "i1"):
        best_bid = feats[f"{inst}_bid_price_extreme_high"]
        best_ask = feats[f"{inst}_ask_price_extreme_low"]
        feats[f"{inst}_spread"] = best_ask - best_bid
        feats[f"{inst}_mid"] = (best_ask + best_bid) / 2
    feats["cross_mid_gap"] = feats["i0_mid"] - feats["i1_mid"]

    return pd.DataFrame(feats, index=df.index)


def main():
    canon = json.loads((ARTIFACTS_DIR / "canonical_order.json").read_text())
    df = pd.read_parquet(ARTIFACTS_DIR / "valid_sample.parquet")
    df = df[df["need_prediction"]].reset_index(drop=True)

    feat_df = build_features(df, canon)
    t0 = df["t0"].to_numpy(dtype=np.float64)
    t1 = df["t1"].to_numpy(dtype=np.float64)

    corr = {}
    for c in feat_df.columns:
        x = feat_df[c].to_numpy(dtype=np.float64)
        std_x = x.std()
        if std_x < 1e-12:
            corr[c] = {"corr_t0": 0.0, "corr_t1": 0.0}
            continue
        corr[c] = {
            "corr_t0": float(np.corrcoef(x, t0)[0, 1]),
            "corr_t1": float(np.corrcoef(x, t1)[0, 1]),
        }

    out_path = TABLES_DIR / "domain_feature_correlation.json"
    out_path.write_text(json.dumps({
        "n_features": len(feat_df.columns), "n_rows": len(feat_df), "correlation": corr,
    }, indent=2))

    feat_df.to_parquet(ARTIFACTS_DIR / "domain_features_valid_sample.parquet")

    ranked_t0 = sorted(corr.items(), key=lambda kv: -abs(kv[1]["corr_t0"]))
    ranked_t1 = sorted(corr.items(), key=lambda kv: -abs(kv[1]["corr_t1"]))
    print(f"{len(feat_df.columns)} domain features built (from 112 raw)\n")
    print("Top 15 |corr| vs t0:")
    for name, c in ranked_t0[:15]:
        print(f"  {name:24s} corr_t0={c['corr_t0']:+.4f}  corr_t1={c['corr_t1']:+.4f}")
    print("\nTop 15 |corr| vs t1:")
    for name, c in ranked_t1[:15]:
        print(f"  {name:24s} corr_t0={c['corr_t0']:+.4f}  corr_t1={c['corr_t1']:+.4f}")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
