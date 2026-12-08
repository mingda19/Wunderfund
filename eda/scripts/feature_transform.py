"""Phase 3 — fast (numpy-native, no pandas) causal feature transforms shared
by the LightGBM training-set builder and its streaming PredictionModel.

Two pieces:
  - `domain_features_row`: the 65-dim per-row domain transform from
    domain_features.py, reimplemented on a raw (112,) numpy array for
    speed (this gets called millions of times in the eval harness).
  - `CausalEmaState`: O(1)-per-step exponential moving average state for a
    handful of the domain features (fast/slow EMA + EMA-of-squared-dev as
    a volatility proxy), reset per sequence. Matches pandas
    `.ewm(span=W, adjust=False).mean()` exactly, so offline (vectorized,
    pandas) and online (streaming, this class) feature construction agree.
"""
from __future__ import annotations

import json

import numpy as np

from common import ARTIFACTS_DIR, FEATURE_COLUMNS, FEATURE_GROUPS

_COL_INDEX = {c: i for i, c in enumerate(FEATURE_COLUMNS)}


def _idx(cols):
    return np.array([_COL_INDEX[c] for c in cols], dtype=np.int64)


def _load_canonical_order():
    canon = json.loads((ARTIFACTS_DIR / "canonical_order.json").read_text())
    order_idx = {}
    for gname in ("i0_bid_price", "i0_ask_price", "i1_bid_price", "i1_ask_price"):
        order_idx[gname] = _idx(canon[gname]["order_low_to_high_mean"])
    return order_idx


_ORDER_IDX = _load_canonical_order()
_VOL_IDX = {g: _idx(FEATURE_GROUPS[g]) for g in
            ("i0_bid_vol", "i0_ask_vol", "i1_bid_vol", "i1_ask_vol")}
_TRADE_IDX = {g: _idx(FEATURE_GROUPS[g]) for g in
              ("i0_trade_price", "i0_trade_vol", "i1_trade_price", "i1_trade_vol")}
_ADDITIONAL_IDX = _idx(FEATURE_GROUPS["additional"])

DOMAIN_FEATURE_NAMES = []
for inst in ("i0", "i1"):
    for side in ("bid_price", "ask_price"):
        for stat in ("extreme_high", "extreme_low", "range", "mean", "std"):
            DOMAIN_FEATURE_NAMES.append(f"{inst}_{side}_{stat}")
    for side in ("bid_vol", "ask_vol"):
        for stat in ("sum", "mean", "std", "max"):
            DOMAIN_FEATURE_NAMES.append(f"{inst}_{side}_{stat}")
    for group in ("trade_price", "trade_vol"):
        for stat in ("sum", "mean", "std", "max"):
            DOMAIN_FEATURE_NAMES.append(f"{inst}_{group}_{stat}")
for a in FEATURE_GROUPS["additional"]:
    DOMAIN_FEATURE_NAMES.append(a)
for inst in ("i0", "i1"):
    DOMAIN_FEATURE_NAMES += [f"{inst}_spread", f"{inst}_mid"]
DOMAIN_FEATURE_NAMES.append("cross_mid_gap")

N_DOMAIN = len(DOMAIN_FEATURE_NAMES)
assert N_DOMAIN == 65, N_DOMAIN

EMA_BASE_FEATURES = ["i0_mid", "i0_spread", "i1_mid", "i1_spread", "cross_mid_gap"]
EMA_SPANS = (20, 200)


def domain_features_row(raw):
    """raw: (112,) float64 array -> (65,) float64 domain feature vector."""
    out = np.empty(N_DOMAIN, dtype=np.float64)
    p = 0
    extremes = {}
    for inst in ("i0", "i1"):
        for side in ("bid_price", "ask_price"):
            idx = _ORDER_IDX[f"{inst}_{side}"]
            vals = raw[idx]
            hi, lo = vals[-1], vals[0]
            out[p] = hi; out[p + 1] = lo; out[p + 2] = hi - lo
            out[p + 3] = vals.mean(); out[p + 4] = vals.std()
            p += 5
            extremes[f"{inst}_{side}"] = (hi, lo)
        for side in ("bid_vol", "ask_vol"):
            vals = raw[_VOL_IDX[f"{inst}_{side}"]]
            out[p] = vals.sum(); out[p + 1] = vals.mean()
            out[p + 2] = vals.std(); out[p + 3] = vals.max()
            p += 4
        for group in ("trade_price", "trade_vol"):
            vals = raw[_TRADE_IDX[f"{inst}_{group}"]]
            out[p] = vals.sum(); out[p + 1] = vals.mean()
            out[p + 2] = vals.std(); out[p + 3] = vals.max()
            p += 4
    n_add = len(_ADDITIONAL_IDX)
    out[p:p + n_add] = raw[_ADDITIONAL_IDX]
    p += n_add
    mids = {}
    for inst in ("i0", "i1"):
        best_bid = extremes[f"{inst}_bid_price"][0]   # extreme_high
        best_ask = extremes[f"{inst}_ask_price"][1]   # extreme_low
        spread = best_ask - best_bid
        mid = (best_ask + best_bid) / 2
        out[p] = spread; out[p + 1] = mid
        p += 2
        mids[inst] = mid
    out[p] = mids["i0"] - mids["i1"]
    p += 1
    assert p == N_DOMAIN
    return out


# indices of EMA_BASE_FEATURES within the 65-dim domain vector
_EMA_BASE_IDX = np.array([DOMAIN_FEATURE_NAMES.index(n) for n in EMA_BASE_FEATURES])


class CausalEmaState:
    """O(1)-per-step EMA state (fast, slow, diff, fast-vol) for a subset of
    domain features. Call `reset()` on new seq_ix, `update(domain_vec)` on
    every row (including warm-up), `features()` for the current 20-dim
    extra feature vector."""

    def __init__(self, spans=EMA_SPANS):
        self.spans = spans
        self.alphas = [2.0 / (s + 1) for s in spans]
        self.reset()

    def reset(self):
        n = len(_EMA_BASE_IDX)
        self.ema = [None, None]  # per span
        self.ema_sqdev = None    # squared deviation from fast EMA, smoothed at slow span
        self._n = n

    def update(self, domain_vec):
        x = domain_vec[_EMA_BASE_IDX]
        for i, a in enumerate(self.alphas):
            if self.ema[i] is None:
                self.ema[i] = x.copy()
            else:
                self.ema[i] = a * x + (1 - a) * self.ema[i]
        dev2 = (x - self.ema[0]) ** 2
        a_slow = self.alphas[1]
        if self.ema_sqdev is None:
            self.ema_sqdev = dev2
        else:
            self.ema_sqdev = a_slow * dev2 + (1 - a_slow) * self.ema_sqdev

    def features(self):
        fast, slow = self.ema[0], self.ema[1]
        diff = fast - slow
        vol = np.sqrt(np.clip(self.ema_sqdev, 0, None))
        return np.concatenate([fast, slow, diff, vol])


EMA_FEATURE_NAMES = (
    [f"ema_fast_{n}" for n in EMA_BASE_FEATURES] +
    [f"ema_slow_{n}" for n in EMA_BASE_FEATURES] +
    [f"ema_diff_{n}" for n in EMA_BASE_FEATURES] +
    [f"ema_vol_{n}" for n in EMA_BASE_FEATURES]
)
assert len(EMA_FEATURE_NAMES) == 20

ALL_LGBM_FEATURE_NAMES = DOMAIN_FEATURE_NAMES + EMA_FEATURE_NAMES
