"""Phase 3 — causal TCN architecture, shared by training and inference.

Standard WaveNet/Bai-et-al-style TCN block: dilated causal Conv1d (left
zero-pad by (kernel-1)*dilation so output[t] only sees inputs <= t),
weight-normalized, ReLU, dropout, residual connection. Stacking dilations
1,2,4,...,64 over 7 layers with kernel_size=3 gives a receptive field of
255 steps — large enough to capture meaningful order-book history. Recomputing
the whole window on every step is too slow for inference, so
tcn_streaming.py runs the same network incrementally.
"""
from __future__ import annotations

import torch
import torch.nn as nn

KERNEL_SIZE = 3
DILATIONS = (1, 2, 4, 8, 16, 32, 64)
RECEPTIVE_FIELD = 1 + (KERNEL_SIZE - 1) * sum(DILATIONS)  # = 255
CHANNELS = 48
N_INPUT = 112
N_OUTPUT = 2


class CausalConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dilation, dropout=0.1):
        super().__init__()
        pad = (KERNEL_SIZE - 1) * dilation
        self.pad = pad
        self.conv = nn.utils.parametrizations.weight_norm(
            nn.Conv1d(in_ch, out_ch, KERNEL_SIZE, dilation=dilation))
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else None

    def forward(self, x):
        # x: (batch, channels, time)
        out = nn.functional.pad(x, (self.pad, 0))
        out = self.conv(out)
        out = self.relu(out)
        out = self.dropout(out)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class CausalTCN(nn.Module):
    def __init__(self, n_input=N_INPUT, channels=CHANNELS, dilations=DILATIONS,
                 n_output=N_OUTPUT, dropout=0.1):
        super().__init__()
        layers = []
        in_ch = n_input
        for d in dilations:
            layers.append(CausalConvBlock(in_ch, channels, d, dropout=dropout))
            in_ch = channels
        self.blocks = nn.ModuleList(layers)
        self.head = nn.Conv1d(channels, n_output, 1)

    def forward(self, x):
        # x: (batch, n_input, time) -> (batch, n_output, time)
        h = x
        for block in self.blocks:
            h = block(h)
        return self.head(h)
