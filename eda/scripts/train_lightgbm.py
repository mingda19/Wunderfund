"""Phase 3/5 — LightGBM: domain (65) + causal EMA (20) = 85 features, two
independent LGBMRegressor models (t0, t1), trained with sample_weight =
|clip(target,-2,2)| to mirror the WP metric's own weighting (same idea as
train_tcn.py's weighted_mse_loss — consistent treatment across both
models per notes.md's fine-tuning log). Uses feature_transform_fast.py
(numba-JIT, a per-row speedup over the original Python/numpy transform; see
notes.md §8) so building a larger training set is cheap.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import lightgbm as lgb

from common import ARTIFACTS_DIR, FEATURE_COLUMNS
from feature_transform import ALL_LGBM_FEATURE_NAMES
from feature_transform_fast import FastLgbmFeatureState

METRIC_CLIP = 2.0


def build_dataset(parquet_path, n_sequences=None):
    df = pd.read_parquet(parquet_path)
    seq_ids = df["seq_ix"].unique()
    if n_sequences is not None:
        seq_ids = seq_ids[:n_sequences]

    X_rows, y_rows = [], []
    t_start = time.time()
    for i, sid in enumerate(seq_ids):
        seq = df[df["seq_ix"] == sid].sort_values("step_in_seq")
        raw = seq[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
        need = seq["need_prediction"].to_numpy(dtype=bool)
        t0 = seq["t0"].to_numpy(dtype=np.float64)
        t1 = seq["t1"].to_numpy(dtype=np.float64)

        state = FastLgbmFeatureState()
        feats = np.empty((len(seq), len(ALL_LGBM_FEATURE_NAMES)), dtype=np.float64)
        for step in range(len(seq)):
            feats[step] = state.update(raw[step])

        X_rows.append(feats[need])
        y_rows.append(np.column_stack([t0[need], t1[need]]))

        if (i + 1) % 100 == 0:
            print(f"  built {i+1}/{len(seq_ids)} sequences "
                  f"({time.time()-t_start:.1f}s)", flush=True)

    X = np.concatenate(X_rows, axis=0)
    y = np.concatenate(y_rows, axis=0)
    return X, y


def main():
    print("building train feature set...")
    X_train, y_train = build_dataset(ARTIFACTS_DIR / "train_sample_large.parquet", n_sequences=600)
    print(f"train X shape={X_train.shape}")

    print("building valid feature set (for early stopping / sanity check)...")
    X_valid, y_valid = build_dataset(ARTIFACTS_DIR / "valid_sample.parquet", n_sequences=30)
    print(f"valid X shape={X_valid.shape}")

    w_train = np.clip(y_train, -METRIC_CLIP, METRIC_CLIP)
    w_valid = np.clip(y_valid, -METRIC_CLIP, METRIC_CLIP)

    models = {}
    for i, name in enumerate(("t0", "t1")):
        print(f"training LightGBM for {name}...")
        model = lgb.LGBMRegressor(
            n_estimators=600, num_leaves=31, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=200,
            n_jobs=-1, verbose=-1,
        )
        model.fit(
            X_train, y_train[:, i], sample_weight=np.abs(w_train[:, i]),
            eval_set=[(X_valid, y_valid[:, i])],
            eval_sample_weight=[np.abs(w_valid[:, i])],
            eval_metric="l2",
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        models[name] = model
        pred = model.predict(X_valid)
        corr = np.corrcoef(pred, y_valid[:, i])[0, 1]
        print(f"  {name}: best_iter={model.best_iteration_}  "
              f"valid_corr={corr:.4f}")
        model.booster_.save_model(str(ARTIFACTS_DIR / f"lgbm_{name}.txt"))

    print(f"\nwrote {ARTIFACTS_DIR / 'lgbm_t0.txt'} and lgbm_t1.txt")


if __name__ == "__main__":
    main()
