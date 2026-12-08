"""PLS-augmented causal TCN submission.

Same pure-numpy streaming TCN as solution.py (fused-matmul incremental
inference; see solution.py's docstring for the streaming math and the
matmul fusion). This checkpoint takes 132 input channels: the 112
standardized raw features plus 20 supervised PLS factor-compression
components (see eda/notes.md, sections 6 and 11).

solution.py feeds only the 112 standardized features into the TCN, so it
cannot load this checkpoint (shape mismatch at the first layer's fused
matmul). This file applies the PLS projection first (one (20,112) matvec,
about 2.3us/row) and then runs the same TCN code.

Measured on this checkpoint (8 layers, dilations 1..128, 132-channel input):
  - TCN compute only: ~54.9us/row
  - PLS projection: ~2.3us/row
  - projected total for a 1,873-sequence test set: ~36 min, inside the
    60-minute budget.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

KERNEL_SIZE = 3
_ARTIFACT_DIR = Path(__file__).resolve().parent


def _load_weights():
    d = np.load(_ARTIFACT_DIR / "tcn_full_PLS_best_numpy.npz")
    n_layers = int(d["n_layers"])
    layers = []
    for i in range(n_layers):
        dw = d[f"dw{i}"]
        layers.append({
            "w": d[f"w{i}"], "b": d[f"b{i}"],
            "dw": dw if dw.size > 0 else None,
            "db": d[f"db{i}"] if dw.size > 0 else None,
            "dilation": int(d[f"dilation{i}"]),
            "in_ch": d[f"w{i}"].shape[1],
        })
    return layers, d["head_w"], d["head_b"]


def _load_standardization():
    d = np.load(_ARTIFACT_DIR / "standardization.npz")
    return d["mean"], d["std"]


def _load_pls():
    d = np.load(_ARTIFACT_DIR / "pls_weights.npz")
    return d["x_mean"], d["rotations"]  # (112,), (112, 20)


class StreamingCausalTCN:
    """Same class as solution.py (see there for the fused-matmul details).
    Duplicated rather than imported so this file is self-contained and can
    be packaged as a submission on its own."""

    def __init__(self, layers, head_w, head_b):
        self.layers = layers
        self.head_w = head_w
        self.head_b = head_b
        self.ws_fused = [layer["w"].transpose(0, 2, 1).reshape(layer["w"].shape[0], -1)
                          for layer in layers]
        self.reset()

    def reset(self):
        self.buffers = []
        for layer in self.layers:
            buf_len = (KERNEL_SIZE - 1) * layer["dilation"] + 1
            self.buffers.append(np.zeros((buf_len, layer["in_ch"]), dtype=np.float64))

    def step(self, x):
        cur = x
        for i, layer in enumerate(self.layers):
            buf = self.buffers[i]
            buf[:-1] = buf[1:]
            buf[-1] = cur

            d = layer["dilation"]
            taps = np.concatenate([buf[0], buf[d], buf[-1]])
            conv_out = self.ws_fused[i] @ taps + layer["b"]
            conv_out = np.maximum(conv_out, 0.0)

            if layer["dw"] is not None:
                res = layer["dw"] @ cur + layer["db"]
            else:
                res = cur
            cur = np.maximum(conv_out + res, 0.0)

        return self.head_w @ cur + self.head_b


class PredictionModel:
    def __init__(self):
        layers, head_w, head_b = _load_weights()
        self.mean, self.std = _load_standardization()
        self.pls_x_mean, self.pls_rotations = _load_pls()
        self.tcn = StreamingCausalTCN(layers, head_w, head_b)
        self.seq_ix = None

    def predict(self, data_point):
        if data_point.seq_ix != self.seq_ix:
            self.seq_ix = data_point.seq_ix
            self.tcn.reset()

        raw = np.asarray(data_point.state, dtype=np.float64)
        std_row = (raw - self.mean) / self.std
        pls_row = (std_row - self.pls_x_mean) @ self.pls_rotations  # (20,)
        full_row = np.concatenate([std_row, pls_row])  # (132,)
        pred = self.tcn.step(full_row)

        if not data_point.need_prediction:
            return None
        return pred.astype(np.float32)


if __name__ == "__main__":
    import argparse
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from utils import ScorerStepByStep

    parser = argparse.ArgumentParser()
    parser.add_argument("--validation", required=True)
    args = parser.parse_args()
    print(ScorerStepByStep(args.validation).score(PredictionModel()))
