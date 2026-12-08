"""Phase 3 — PredictionModel-compatible wrapper around the trained LightGBM
models, for evaluation via eval_harness.py (and a template for the real
submission solution.py, modulo the artifact loading path)."""
from __future__ import annotations

import numpy as np
import lightgbm as lgb

from common import ARTIFACTS_DIR
from feature_transform_fast import FastLgbmFeatureState


class LightGBMPredictionModel:
    def __init__(self):
        self.booster_t0 = lgb.Booster(model_file=str(ARTIFACTS_DIR / "lgbm_t0.txt"))
        self.booster_t1 = lgb.Booster(model_file=str(ARTIFACTS_DIR / "lgbm_t1.txt"))
        # raw C++ predict, skip sklearn/pandas wrapper overhead
        self.booster_t0.params["num_threads"] = 1
        self.booster_t1.params["num_threads"] = 1
        self.seq_ix = None
        self.state = FastLgbmFeatureState()

    def predict(self, data_point):
        if data_point.seq_ix != self.seq_ix:
            self.seq_ix = data_point.seq_ix
            self.state.reset()

        raw = np.asarray(data_point.state, dtype=np.float64)
        feats = self.state.update(raw)

        if not data_point.need_prediction:
            return None

        feats2d = feats.reshape(1, -1)
        p0 = self.booster_t0.predict(feats2d, num_threads=1)[0]
        p1 = self.booster_t1.predict(feats2d, num_threads=1)[0]
        return np.array([p0, p1], dtype=np.float32)
