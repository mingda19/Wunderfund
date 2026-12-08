"""Phase 5 — cheap PLS projection (the supervised factor-compression layer
from Phase 2 §6/notes.md) shared by TCN training (vectorized) and the
streaming PredictionModel (per-row). A single (112,)x(112,K) mat-vec per
row — negligible cost next to the TCN/LightGBM inference themselves.

K=20 components: notes.md §6 found this is where the held-out PLS fit
peaks (R2_t0=0.127, R2_t1=0.237) before mildly overfitting past k=20.
"""
from __future__ import annotations

import numpy as np

from common import ARTIFACTS_DIR

N_PLS_COMPONENTS = 20

_pls = np.load(ARTIFACTS_DIR / "pls_model.npz")
PLS_MEAN = _pls["mean_"].astype(np.float64)        # train_full_stats standardization
PLS_SCALE = _pls["scale_"].astype(np.float64)
PLS_X_MEAN = _pls["x_mean_"].astype(np.float64)     # PLS's own centering (fit on standardized x)
PLS_ROTATIONS = _pls["rotations_"][:, :N_PLS_COMPONENTS].astype(np.float64)  # (112, 20)


def pls_scores(raw_std):
    """raw_std: (112,) already standardized by train_full_stats mean/std
    (the same standardization TCN/LightGBM already apply) -> (20,) PLS scores."""
    return (raw_std - PLS_X_MEAN) @ PLS_ROTATIONS


def pls_scores_batch(raw_std_2d):
    """raw_std_2d: (n, 112) -> (n, 20)."""
    return (raw_std_2d - PLS_X_MEAN) @ PLS_ROTATIONS
