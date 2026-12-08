"""Phase 4 — true incremental (WaveNet-style) streaming inference for the
causal TCN, replacing tcn_predict_model.py's naive approach of rerunning a
full 255-step forward pass in eager PyTorch on every single row (measured
at 1141us/row, ~12x over budget).

Key idea: a causal dilated conv layer with kernel=3, dilation=d needs only
3 specific past inputs to produce its next output — at offsets -2d, -d, 0
relative to the current step (left zero-padding in CausalConvBlock makes the
conv causal). So each
layer keeps a small ring buffer of size 2d+1 of its *own* input stream and
does an O(1) update (three (out_ch,in_ch) x (in_ch,) mat-vecs) per step,
instead of recomputing a conv over the whole receptive-field window. Total
compute per step across all 7 layers is a few tens of thousands of MACs —
orders of magnitude less than the windowed approach, which redid the full
O(receptive_field) convolution from scratch on every row.

Weights are pulled directly from the trained CausalTCN's `.conv.weight` /
`.conv.bias` (PyTorch's parametrization system exposes the already-computed
effective weight_norm weight there, no manual g/v reconstruction needed).
Verified numerically against the batched full-sequence PyTorch forward
pass (max abs diff ~1e-5, float32 accumulation noise; see notes.md §8).
"""
from __future__ import annotations

import numpy as np
import torch

from tcn_model import CausalTCN, KERNEL_SIZE


def _extract_weights(model: CausalTCN):
    layers = []
    for block in model.blocks:
        # read dilation from the actual conv layer, not a module-level
        # constant — a model built with non-default DILATIONS (e.g. a
        # different layer count) would otherwise silently get truncated/
        # misassigned dilations via zip() with the wrong-length constant
        d = block.conv.dilation[0]
        w = block.conv.weight.detach().numpy().astype(np.float64)  # (out_ch, in_ch, K)
        b = block.conv.bias.detach().numpy().astype(np.float64)    # (out_ch,)
        if block.downsample is not None:
            dw = block.downsample.weight.detach().numpy().astype(np.float64)[:, :, 0]  # (out_ch,in_ch)
            db = block.downsample.bias.detach().numpy().astype(np.float64)
        else:
            dw, db = None, None
        layers.append({"w": w, "b": b, "dw": dw, "db": db, "dilation": d,
                        "in_ch": w.shape[1], "out_ch": w.shape[0]})
    head_w = model.head.weight.detach().numpy().astype(np.float64)[:, :, 0]  # (n_out, channels)
    head_b = model.head.bias.detach().numpy().astype(np.float64)
    return layers, head_w, head_b


class StreamingCausalTCN:
    def __init__(self, model: CausalTCN):
        self.layers, self.head_w, self.head_b = _extract_weights(model)
        self.reset()

    def reset(self):
        self.buffers = []
        for layer in self.layers:
            buf_len = (KERNEL_SIZE - 1) * layer["dilation"] + 1  # = 2d+1
            self.buffers.append(np.zeros((buf_len, layer["in_ch"]), dtype=np.float64))

    def step(self, x):
        """x: (n_input,) raw standardized features for the current step ->
        (n_output,) prediction."""
        cur = x
        for i, layer in enumerate(self.layers):
            buf = self.buffers[i]
            buf[:-1] = buf[1:]
            buf[-1] = cur

            d = layer["dilation"]
            tap_old, tap_mid, tap_new = buf[0], buf[d], buf[-1]
            w = layer["w"]  # (out_ch, in_ch, 3)
            conv_out = w[:, :, 0] @ tap_old + w[:, :, 1] @ tap_mid + w[:, :, 2] @ tap_new + layer["b"]
            conv_out = np.maximum(conv_out, 0.0)  # ReLU (dropout is identity in eval mode)

            if layer["dw"] is not None:
                res = layer["dw"] @ cur + layer["db"]
            else:
                res = cur
            cur = np.maximum(conv_out + res, 0.0)  # final ReLU in CausalConvBlock

        return self.head_w @ cur + self.head_b
