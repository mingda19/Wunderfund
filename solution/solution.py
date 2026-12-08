"""Causal TCN submission with pure-numpy streaming inference.

Architecture: 7-layer causal dilated Conv1d (kernel=3, dilations 1..64,
receptive field 255 steps, 48 channels), trained on the standardized raw
112 features with an MSE loss weighted by |clip(target,-2,2)|.

Inference is pure numpy (no torch at runtime). Each conv layer keeps a
ring buffer of its own required past inputs (2*dilation+1) and does an
O(1) update per step (incremental streaming, not a windowed replay).
Outputs match the batched PyTorch forward pass to ~1e-6.

Each layer's 3 dilated-conv taps are fused into a single matmul
(concatenate the 3 tap vectors and reshape the kernel to match). This is
the same linear algebra as 3 separate matvecs, with one BLAS call instead
of 3. Profiling showed the per-step cost was numpy/BLAS call dispatch on
many tiny matvecs, not FLOPs; float32 vs float64 made no measurable
difference. The fused form matches the unfused one to ~1e-15 (float64
rounding).

Measured 44.9us/row on a single CPU thread (66.9us/row before fusion),
projecting to ~28 min for a 1,873-sequence test set, inside the 60-minute
budget.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

KERNEL_SIZE = 3
_ARTIFACT_DIR = Path(__file__).resolve().parent


def _load_weights():
    d = np.load(_ARTIFACT_DIR / "tcn_exp2_aux_scale_best_numpy.npz")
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


class StreamingCausalTCN:
    """Incremental causal-conv inference: O(1) compute per step per layer
    via a small ring buffer, not a windowed full-receptive-field replay.

    Each layer's 3 dilated-conv taps are fused into a single matmul: the
    kernel's 3 (out_ch, in_ch) tap-slices are concatenated into one
    (out_ch, 3*in_ch) matrix, applied to the 3 tap vectors concatenated
    into one (3*in_ch,) vector. This equals
    w[:,:,0]@tap_old + w[:,:,1]@tap_mid + w[:,:,2]@tap_new (exact, not an
    approximation). It uses 1 BLAS call per layer instead of 3, which
    reduces the per-call dispatch overhead that dominated run time on
    these tiny matvecs (~33% faster end-to-end)."""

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
        self.tcn = StreamingCausalTCN(layers, head_w, head_b)
        self.seq_ix = None

    def predict(self, data_point):
        if data_point.seq_ix != self.seq_ix:
            self.seq_ix = data_point.seq_ix
            self.tcn.reset()

        raw = np.asarray(data_point.state, dtype=np.float64)
        std_row = (raw - self.mean) / self.std
        pred = self.tcn.step(std_row)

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
