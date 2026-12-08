"""Seeded deep ensemble of causal TCNs with pure-numpy streaming inference.

Members: N independently-seeded training runs of the same architecture
(7-layer causal dilated Conv1d, kernel=3, dilations 1..64, receptive field
255 steps, 48 channels, trained on the standardized raw 112 features with
an MSE loss weighted by |clip(target,-2,2)|). See README.md. The only
difference between members is SEED (weight init and shuffle order). The
ensemble prediction is the plain mean of the members' outputs.

Inference keeps the single-model design (per-layer ring buffer holding only
its own required past inputs, O(1) update per step, 3 dilated-conv taps
fused into one matmul). All members run inside the same matmuls via
block-diagonal weights (see StreamingCausalTCNEnsemble), so the number of
numpy/BLAS calls per step matches a single model.

This is the same linear algebra as running each member separately and
averaging.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

KERNEL_SIZE = 3
_ARTIFACT_DIR = Path(__file__).resolve().parent

MEMBER_FILES = (
    "tcn_exp3_seed1_best_numpy.npz",
    "tcn_exp3_seed2_best_numpy.npz",
)


def _load_weights(filename):
    d = np.load(_ARTIFACT_DIR / filename)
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


def _block_fused_taps(ws):
    """N per-member (out_ch, in_ch, 3) conv kernels -> one block-diagonal
    (N*out_ch, 3*N*in_ch) matrix acting on
    np.concatenate([tap_old, tap_mid, tap_new]) of member-concatenated
    (N*in_ch,) tap vectors. Member m's output rows only see member m's
    input columns (all other entries are exact zeros), so this is the same
    linear algebra as N separate fused matmuls."""
    n = len(ws)
    out_ch, in_ch, _ = ws[0].shape
    big = np.zeros((n * out_ch, KERNEL_SIZE * n * in_ch))
    for m, w in enumerate(ws):
        for k in range(KERNEL_SIZE):
            col = k * n * in_ch + m * in_ch
            big[m * out_ch:(m + 1) * out_ch, col:col + in_ch] = w[:, :, k]
    return big


def _block_diag(mats):
    out_ch, in_ch = mats[0].shape
    big = np.zeros((len(mats) * out_ch, len(mats) * in_ch))
    for m, w in enumerate(mats):
        big[m * out_ch:(m + 1) * out_ch, m * in_ch:(m + 1) * in_ch] = w
    return big


class StreamingCausalTCNEnsemble:
    """N same-architecture streaming TCNs stepped together, outputs averaged.

    Every activation is the members' activations concatenated, i.e.
    (N*ch,), and every layer is a single 2-D matmul:

    - Layer 0 sees the same input row in every member, so its kernels are
      just stacked along the output axis: (N*out_ch, 3*in_ch).
    - Layers 1+ use block-diagonal kernels (see _block_fused_taps).
    - The head's member average is folded into the weights:
      [h_1, ..., h_N] / N, so the head is one (2, N*ch) matmul.

    A batched np.matmul over a (N, out, in) stack was no faster than looping
    over the members (call-dispatch bound either way). This layout keeps
    the call count of a single model."""

    def __init__(self, members):
        ref_layers = members[0][0]
        for layers, _, _ in members[1:]:
            if len(layers) != len(ref_layers) or any(
                    a["w"].shape != b["w"].shape or a["dilation"] != b["dilation"]
                    or (a["dw"] is None) != (b["dw"] is None)
                    for a, b in zip(layers, ref_layers)):
                raise ValueError("ensemble members must share one architecture")

        n = len(members)
        self.layers = []
        for i, ref in enumerate(ref_layers):
            ws = [m[0][i]["w"] for m in members]
            if i == 0:
                w = np.concatenate([w.transpose(0, 2, 1).reshape(w.shape[0], -1) for w in ws])
                if ref["dw"] is not None:
                    dw = np.concatenate([m[0][i]["dw"] for m in members])
                    db = np.concatenate([m[0][i]["db"] for m in members])
                else:
                    # identity residual, fanned out to every member
                    dw = np.tile(np.eye(ref["in_ch"]), (n, 1))
                    db = np.zeros(n * ref["in_ch"])
                in_ch = ref["in_ch"]
            else:
                w = _block_fused_taps(ws)
                if ref["dw"] is not None:
                    dw = _block_diag([m[0][i]["dw"] for m in members])
                    db = np.concatenate([m[0][i]["db"] for m in members])
                else:
                    dw = db = None
                in_ch = n * ref["in_ch"]
            self.layers.append({
                "w": w,
                "b": np.concatenate([m[0][i]["b"] for m in members]),
                "dw": dw,
                "db": db,
                "dilation": ref["dilation"],
                "in_ch": in_ch,
            })

        self.head_w = np.concatenate([m[1] for m in members], axis=1) / n
        self.head_b = np.mean([m[2] for m in members], axis=0)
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
            conv_out = layer["w"] @ taps + layer["b"]
            conv_out = np.maximum(conv_out, 0.0)

            if layer["dw"] is not None:
                res = layer["dw"] @ cur + layer["db"]
            else:
                res = cur
            cur = np.maximum(conv_out + res, 0.0)

        return self.head_w @ cur + self.head_b


class PredictionModel:
    def __init__(self):
        members = [_load_weights(f) for f in MEMBER_FILES]
        self.mean, self.std = _load_standardization()
        self.tcn = StreamingCausalTCNEnsemble(members)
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
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from utils import ScorerStepByStep

    parser = argparse.ArgumentParser()
    parser.add_argument("--validation", required=True)
    args = parser.parse_args()
    print(ScorerStepByStep(args.validation).score(PredictionModel()))
