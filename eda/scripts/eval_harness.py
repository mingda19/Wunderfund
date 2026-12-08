"""Phase 3 — subset-capable local WP evaluation harness.

`utils.ScorerStepByStep` is great for a final full-file check but always
iterates every row group and enforces the exact valid.parquet schema, which
makes it too slow for iterating during model development (the baseline
takes ~12 minutes per full run). `evaluate_model` here reuses the same
DataPoint / BlockAccumulator / weighted_pearson machinery from the starter
pack's utils.py (so results are directly comparable / trustworthy) but
lets you pass a subset of row-group indices from any valid-schema parquet
file, and also reports per-row latency so you can sanity-check the
60-minute / 1-CPU inference budget from docs/submission_guide.md.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pyarrow.parquet as pq

from common import REPO_DIR

sys.path.insert(0, str(REPO_DIR))
from utils import (DataPoint, BlockAccumulator, FEATURE_COLUMNS, TARGET_COLUMNS,  # noqa: E402
                    SEQUENCE_LENGTH, WARMUP)


def evaluate_model(model, dataset_path, group_indices=None, verbose=True):
    pf = pq.ParquetFile(dataset_path)
    if group_indices is None:
        group_indices = range(pf.num_row_groups)

    columns = ["seq_ix", "step_in_seq", "need_prediction", "is_scored",
               *FEATURE_COLUMNS, *TARGET_COLUMNS]
    accumulator = BlockAccumulator()
    n_predict_calls = 0
    t_predict_total = 0.0
    t_start = time.time()

    for k, gi in enumerate(group_indices):
        table = pf.read_row_group(gi, columns=columns)
        seq_ix = int(table["seq_ix"][0].as_py())
        need = table["need_prediction"].to_numpy().astype(bool)
        is_scored = table["is_scored"].to_numpy().astype(bool)
        features = np.column_stack([table[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
        targets = np.column_stack([table[c].to_numpy() for c in TARGET_COLUMNS]).astype(np.float32)

        predictions = np.full((SEQUENCE_LENGTH, 2), np.nan, dtype=np.float32)
        for step in range(SEQUENCE_LENGTH):
            point = DataPoint(seq_ix, step, bool(need[step]), features[step])
            t0 = time.perf_counter()
            value = model.predict(point)
            t_predict_total += time.perf_counter() - t0
            n_predict_calls += 1
            if need[step]:
                value = np.asarray(value, dtype=np.float32)
                if value.shape != (2,) or not np.isfinite(value).all():
                    raise ValueError(f"model must return two finite values, got {value}")
                predictions[step] = value

        accumulator.add(targets, predictions, is_scored & need)

        if verbose and (k + 1) % 25 == 0:
            elapsed = time.time() - t_start
            print(f"  [{k+1}/{len(group_indices) if hasattr(group_indices, '__len__') else '?'}] "
                  f"seqs scored, {elapsed:.1f}s elapsed", flush=True)

    result = accumulator.result()
    result["n_predict_calls"] = n_predict_calls
    result["avg_predict_latency_us"] = 1e6 * t_predict_total / max(n_predict_calls, 1)
    result["elapsed_sec"] = time.time() - t_start
    return result


def project_to_full_test_budget(avg_latency_us, n_sequences=1873, seq_len=SEQUENCE_LENGTH):
    """Rough extrapolation: does this model fit the 60-min / 1-CPU budget?"""
    total_calls = n_sequences * seq_len
    total_sec = avg_latency_us * 1e-6 * total_calls
    return {"assumed_n_sequences": n_sequences, "total_predict_calls": total_calls,
            "projected_total_sec": total_sec, "projected_total_min": total_sec / 60,
            "budget_min": 60, "fits_budget": total_sec / 60 < 60}
