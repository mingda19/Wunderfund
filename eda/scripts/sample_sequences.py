"""Phase 1 EDA — pull a random sample of full sequences into a compact
parquet file for fast, repeated in-memory EDA (histograms, time series,
index-ordering checks) without re-touching the multi-GB source files.
"""
from __future__ import annotations

import argparse

import numpy as np
import pyarrow.parquet as pq
import pyarrow as pa

from common import FEATURE_COLUMNS, TARGET_COLUMNS, TRAIN_PATH, VALID_PATH, ARTIFACTS_DIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", choices=["train", "valid"], required=True)
    ap.add_argument("--n-sequences", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    path = TRAIN_PATH if args.file == "train" else VALID_PATH
    pf = pq.ParquetFile(path)
    n_groups = pf.num_row_groups
    rng = np.random.default_rng(args.seed)
    chosen = rng.choice(n_groups, size=min(args.n_sequences, n_groups), replace=False)
    chosen.sort()

    columns = ["seq_ix", "step_in_seq", "need_prediction"]
    if args.file == "valid":
        columns.append("is_scored")
    columns += FEATURE_COLUMNS + TARGET_COLUMNS

    tables = []
    for i, gi in enumerate(chosen):
        tables.append(pf.read_row_group(int(gi), columns=columns))
        if (i + 1) % 25 == 0:
            print(f"{i+1}/{len(chosen)} sequences read", flush=True)

    combined = pa.concat_tables(tables)
    out_path = ARTIFACTS_DIR / f"{args.out}.parquet"
    # one row group per sequence (20,000 rows) — eval_harness.py and the
    # original starter-pack utils.py both assume this row-group layout
    pq.write_table(combined, out_path, compression="zstd", row_group_size=20_000)
    print(f"wrote {out_path}  rows={combined.num_rows}  sequences={len(chosen)}")


if __name__ == "__main__":
    main()
