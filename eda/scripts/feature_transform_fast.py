"""Phase 4 — numba-JIT'd version of feature_transform.py's per-row domain +
EMA feature computation. The original (feature_transform.py) does ~100+
tiny numpy calls per row (one slice + one reduction per stat); each has
maybe 1-5us of Python/numpy dispatch overhead which dominates at this data
size (hence LightGBM's measured 265us/row — almost none of that is the
actual tree lookup). This module reorders the 112 raw features once into a
single contiguous layout (so every group is a fixed, compile-time-known
slice) and computes the same 65+20=85 outputs in one compiled numba
function with plain scalar loops — no per-call numpy overhead at all.

Numerically verified against feature_transform.py's domain_features_row /
CausalEmaState; the differences are floating-point roundoff only (see
notes.md §8).
"""
from __future__ import annotations

import numpy as np
from numba import njit

from common import FEATURE_COLUMNS
from feature_transform import (_ORDER_IDX, _VOL_IDX, _TRADE_IDX, _ADDITIONAL_IDX,
                                DOMAIN_FEATURE_NAMES, EMA_FEATURE_NAMES,
                                EMA_BASE_FEATURES, EMA_SPANS, N_DOMAIN)

_COL_INDEX = {c: i for i, c in enumerate(FEATURE_COLUMNS)}

# build the single length-112 permutation: grouped layout described above
_GROUP_ORDER = []
for inst in ("i0", "i1"):
    _GROUP_ORDER.append(("price", _ORDER_IDX[f"{inst}_bid_price"]))
    _GROUP_ORDER.append(("price", _ORDER_IDX[f"{inst}_ask_price"]))
    _GROUP_ORDER.append(("agg", _VOL_IDX[f"{inst}_bid_vol"]))
    _GROUP_ORDER.append(("agg", _VOL_IDX[f"{inst}_ask_vol"]))
    _GROUP_ORDER.append(("agg", _TRADE_IDX[f"{inst}_trade_price"]))
    _GROUP_ORDER.append(("agg", _TRADE_IDX[f"{inst}_trade_vol"]))
_GROUP_ORDER.append(("raw", _ADDITIONAL_IDX))

PERM = np.concatenate([idx for _, idx in _GROUP_ORDER]).astype(np.int64)
assert PERM.shape[0] == 112 and len(set(PERM.tolist())) == 112

# EMA base features — positions of EMA_BASE_FEATURES (in feature_transform.py's
# own order) within the 65-dim domain vector, recomputed dynamically so this
# stays correct if either layout changes.
_EMA_BASE_DOMAIN_IDX = np.array(
    [DOMAIN_FEATURE_NAMES.index(n) for n in EMA_BASE_FEATURES], dtype=np.int64)

ALPHA_FAST = 2.0 / (EMA_SPANS[0] + 1)
ALPHA_SLOW = 2.0 / (EMA_SPANS[1] + 1)


@njit(cache=True, fastmath=True)
def _domain_features_grouped(g):
    """g: (112,) reordered raw array -> (65,) domain feature vector, in
    exactly the per-instrument-interleaved order of DOMAIN_FEATURE_NAMES
    (bid_price, ask_price, bid_vol, ask_vol, trade_price, trade_vol per
    instrument, i0 then i1 — NOT all-price-groups-then-all-agg-groups)."""
    out = np.empty(65, dtype=np.float64)
    p = 0
    extreme_hi = np.empty(4, dtype=np.float64)  # i0_bid, i0_ask, i1_bid, i1_ask
    extreme_lo = np.empty(4, dtype=np.float64)
    eh = 0

    # (bid_price_start, ask_price_start, bid_vol_start, ask_vol_start, trade_price_start, trade_vol_start)
    inst_starts = ((0, 11, 22, 33, 44, 48), (52, 63, 74, 85, 96, 100))

    for inst in range(2):
        pb, pa, vb, va, tp, tv = inst_starts[inst]

        for s in (pb, pa):
            m = 0.0
            for k in range(11):
                m += g[s + k]
            mean = m / 11.0
            var = 0.0
            for k in range(11):
                d = g[s + k] - mean
                var += d * d
            std = np.sqrt(var / 11.0)
            hi = g[s + 10]
            lo = g[s]
            out[p] = hi; out[p + 1] = lo; out[p + 2] = hi - lo
            out[p + 3] = mean; out[p + 4] = std
            p += 5
            extreme_hi[eh] = hi
            extreme_lo[eh] = lo
            eh += 1

        for gi in range(4):
            if gi == 0:
                s, n = vb, 11
            elif gi == 1:
                s, n = va, 11
            elif gi == 2:
                s, n = tp, 4
            else:
                s, n = tv, 4
            total = 0.0
            mx = g[s]
            for k in range(n):
                v = g[s + k]
                total += v
                if v > mx:
                    mx = v
            mean = total / n
            var = 0.0
            for k in range(n):
                d = g[s + k] - mean
                var += d * d
            std = np.sqrt(var / n)
            out[p] = total; out[p + 1] = mean; out[p + 2] = std; out[p + 3] = mx
            p += 4

    # additional a0..a7 at g[104:112]
    for k in range(8):
        out[p + k] = g[104 + k]
    p += 8

    # spread/mid per instrument (extreme_hi/lo order: i0_bid,i0_ask,i1_bid,i1_ask)
    i0_best_bid, i0_best_ask = extreme_hi[0], extreme_lo[1]
    i1_best_bid, i1_best_ask = extreme_hi[2], extreme_lo[3]
    i0_spread = i0_best_ask - i0_best_bid
    i0_mid = (i0_best_ask + i0_best_bid) / 2.0
    i1_spread = i1_best_ask - i1_best_bid
    i1_mid = (i1_best_ask + i1_best_bid) / 2.0
    out[p] = i0_spread; out[p + 1] = i0_mid
    out[p + 2] = i1_spread; out[p + 3] = i1_mid
    out[p + 4] = i0_mid - i1_mid
    return out


@njit(cache=True, fastmath=True)
def _ema_update(ema_base, ema_fast, ema_slow, ema_sqdev, has_state):
    n = ema_base.shape[0]
    new_fast = np.empty(n, dtype=np.float64)
    new_slow = np.empty(n, dtype=np.float64)
    new_sqdev = np.empty(n, dtype=np.float64)
    for i in range(n):
        x = ema_base[i]
        if not has_state:
            f = x
            s = x
        else:
            f = ALPHA_FAST * x + (1 - ALPHA_FAST) * ema_fast[i]
            s = ALPHA_SLOW * x + (1 - ALPHA_SLOW) * ema_slow[i]
        new_fast[i] = f
        new_slow[i] = s
        dev2 = (x - f) ** 2
        if not has_state:
            sq = dev2
        else:
            sq = ALPHA_SLOW * dev2 + (1 - ALPHA_SLOW) * ema_sqdev[i]
        new_sqdev[i] = sq
    return new_fast, new_slow, new_sqdev


class FastLgbmFeatureState:
    """Drop-in replacement for (domain_features_row + CausalEmaState),
    numba-accelerated. `update(raw)` -> (85,) feature vector matching
    ALL_LGBM_FEATURE_NAMES order exactly."""

    def __init__(self):
        self.reset()

    def reset(self):
        self._has_state = False
        self.ema_fast = np.zeros(5, dtype=np.float64)
        self.ema_slow = np.zeros(5, dtype=np.float64)
        self.ema_sqdev = np.zeros(5, dtype=np.float64)

    def update(self, raw):
        g = raw[PERM]
        dv = _domain_features_grouped(g)
        base = dv[_EMA_BASE_DOMAIN_IDX]
        self.ema_fast, self.ema_slow, self.ema_sqdev = _ema_update(
            base, self.ema_fast, self.ema_slow, self.ema_sqdev, self._has_state)
        self._has_state = True
        diff = self.ema_fast - self.ema_slow
        vol = np.sqrt(np.clip(self.ema_sqdev, 0, None))
        return np.concatenate((dv, self.ema_fast, self.ema_slow, diff, vol))
