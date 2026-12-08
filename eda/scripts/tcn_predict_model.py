"""Phase 3/4/5 — PredictionModel-compatible wrapper around the trained TCN,
using true incremental (WaveNet-style) streaming inference (tcn_streaming.py).
Supports both the current checkpoint format (dict with state_dict/n_input/
use_pls, saved by train_tcn.py since Phase 5) and the older raw-state_dict
checkpoints from Phase 3/4c, for backward compatibility.
"""
from __future__ import annotations

import json

import numpy as np
import torch

from common import ARTIFACTS_DIR, TABLES_DIR, FEATURE_COLUMNS
from tcn_model import CausalTCN, N_INPUT
from tcn_streaming import StreamingCausalTCN
from pls_transform import pls_scores, N_PLS_COMPONENTS

torch.set_num_threads(1)


def _load_checkpoint(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        return ckpt["state_dict"], ckpt.get("n_input", N_INPUT), ckpt.get("use_pls", False)
    return ckpt, N_INPUT, False  # old-format raw state_dict


class TCNPredictionModel:
    def __init__(self, model_file="tcn_model.pt"):
        stats = json.loads((TABLES_DIR / "train_full_stats.json").read_text())
        self.means = np.array([stats["stats_need_prediction_rows"][c]["mean"] for c in FEATURE_COLUMNS])
        stds = np.array([stats["stats_need_prediction_rows"][c]["std"] for c in FEATURE_COLUMNS])
        self.stds = np.where(stds < 1e-8, 1.0, stds)

        state_dict, n_input, self.use_pls = _load_checkpoint(ARTIFACTS_DIR / model_file)
        model = CausalTCN(n_input=n_input)
        model.load_state_dict(state_dict)
        model.eval()
        self.stream = StreamingCausalTCN(model)

        self.seq_ix = None

    def predict(self, data_point):
        if data_point.seq_ix != self.seq_ix:
            self.seq_ix = data_point.seq_ix
            self.stream.reset()

        raw = np.asarray(data_point.state, dtype=np.float64)
        std_row = (raw - self.means) / self.stds
        if self.use_pls:
            std_row = np.concatenate([std_row, pls_scores(std_row)])
        pred = self.stream.step(std_row)

        if not data_point.need_prediction:
            return None
        return pred.astype(np.float32)
