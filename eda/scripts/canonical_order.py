"""Phase 1 EDA — derive the canonical depth-rank order for each order-book
column group from the per-feature means in valid_full_stats.json
(streaming_stats.py output), and record per-adjacent-pair confidence to flag
which pairs are only "mostly" ordered (i.e. close, flip-prone depth levels)
rather than always ordered.

Output: artifacts/canonical_order.json — for each group, the column names
sorted by ascending global mean (low -> high), plus per-adjacent-pair
P(left > right) confidence computed on valid_sample.parquet.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common import ARTIFACTS_DIR, TABLES_DIR, FEATURE_GROUPS

ORDERBOOK_GROUPS = {k: v for k, v in FEATURE_GROUPS.items()
                     if k not in ("additional",)}


def main():
    stats = json.loads((TABLES_DIR / "valid_full_stats.json").read_text())
    means = {k: v["mean"] for k, v in stats["stats_need_prediction_rows"].items()}

    sample_df = pd.read_parquet(ARTIFACTS_DIR / "valid_sample.parquet")
    sample_df = sample_df[sample_df["need_prediction"]]

    canonical = {}
    for gname, cols in ORDERBOOK_GROUPS.items():
        col_means = {c: means[c] for c in cols}
        order = sorted(cols, key=lambda c: col_means[c])
        arr = sample_df[order].to_numpy(dtype=np.float64)
        adj_conf = []
        for i in range(len(order) - 1):
            p = float(np.mean(arr[:, i] < arr[:, i + 1]))
            adj_conf.append({"pair": [order[i], order[i + 1]], "p_ascending": round(p, 4)})
        canonical[gname] = {
            "order_low_to_high_mean": order,
            "means": {c: round(col_means[c], 4) for c in order},
            "adjacent_pair_confidence": adj_conf,
        }

    out_path = ARTIFACTS_DIR / "canonical_order.json"
    out_path.write_text(json.dumps(canonical, indent=2))
    print(f"wrote {out_path}\n")
    for gname, info in canonical.items():
        weak = [p for p in info["adjacent_pair_confidence"] if p["p_ascending"] < 0.9]
        print(f"{gname:14s} order: {info['order_low_to_high_mean']}")
        if weak:
            print(f"{'':14s} weak/flip-prone adjacent pairs: {weak}")
    print()


if __name__ == "__main__":
    main()
