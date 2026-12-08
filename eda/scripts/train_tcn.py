"""Phase 3/5 — train the causal TCN on the (standardized) raw 112 features,
optionally augmented with the 20-dim PLS factor-compression layer from
pls_transform.py (--use-pls). Full-sequence causal-conv training (one
forward pass per sequence covers all 19,901 need_prediction steps at
once — only inference needs to be causal step by step, which
tcn_predict_model.py implements separately via tcn_streaming.py).

Saves the checkpoint with the best validation weighted-Pearson-style
correlation (mean of corr_t0, corr_t1), not just the final epoch — Phase
4c's run showed val correlation plateaus/overfits past ~epoch 9-10 while
train loss keeps falling.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from common import ARTIFACTS_DIR, TABLES_DIR, FEATURE_COLUMNS, WARMUP
from tcn_model import CausalTCN, N_INPUT
from pls_transform import pls_scores_batch, N_PLS_COMPONENTS

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
METRIC_CLIP = 2.0


def weighted_mse_loss(pred, target):
    """Mirrors the WP metric's |clip(target,-2,2)| weighting — emphasizes
    getting large-magnitude (highly-weighted-at-scoring-time) moves right,
    rather than every prediction equally as plain MSE does."""
    w = torch.clamp(target, -METRIC_CLIP, METRIC_CLIP).abs()
    return (w * (pred - target) ** 2).sum() / w.sum().clamp_min(1e-8)


def load_sequences(parquet_path, means, stds, n_sequences=None, use_pls=False):
    df = pd.read_parquet(parquet_path)
    seq_ids = df["seq_ix"].unique()
    if n_sequences is not None:
        seq_ids = seq_ids[:n_sequences]
    n_ch = N_INPUT + (N_PLS_COMPONENTS if use_pls else 0)
    X = np.empty((len(seq_ids), n_ch, 20000), dtype=np.float32)
    Y = np.empty((len(seq_ids), 2, 20000), dtype=np.float32)
    for i, sid in enumerate(seq_ids):
        seq = df[df["seq_ix"] == sid].sort_values("step_in_seq")
        raw = seq[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
        raw_std = (raw - means) / stds
        if use_pls:
            pls = pls_scores_batch(raw_std)  # (20000, 20)
            full = np.concatenate([raw_std, pls], axis=1)
        else:
            full = raw_std
        X[i] = full.T.astype(np.float32)
        Y[i, 0] = seq["t0"].to_numpy(dtype=np.float32)
        Y[i, 1] = seq["t1"].to_numpy(dtype=np.float32)
    return torch.from_numpy(X), torch.from_numpy(Y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-file", default="train_sample_large")
    ap.add_argument("--n-train", type=int, default=600)
    ap.add_argument("--n-valid", type=int, default=30)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--plain-mse", action="store_true", help="disable the WP-weighted loss")
    ap.add_argument("--use-pls", action="store_true", help="augment input with 20 PLS components")
    ap.add_argument("--out", default="tcn_model_v3.pt")
    args = ap.parse_args()
    weighted_loss = not args.plain_mse

    stats = json.loads((TABLES_DIR / "train_full_stats.json").read_text())
    means = np.array([stats["stats_need_prediction_rows"][c]["mean"] for c in FEATURE_COLUMNS])
    stds = np.array([stats["stats_need_prediction_rows"][c]["std"] for c in FEATURE_COLUMNS])
    stds = np.where(stds < 1e-8, 1.0, stds)

    print(f"device={DEVICE}  weighted_loss={weighted_loss}  use_pls={args.use_pls}")
    print("loading train sequences...")
    X_train, Y_train = load_sequences(ARTIFACTS_DIR / f"{args.train_file}.parquet", means, stds,
                                       n_sequences=args.n_train, use_pls=args.use_pls)
    print("loading valid sequences...")
    X_valid, Y_valid = load_sequences(ARTIFACTS_DIR / "valid_sample.parquet", means, stds,
                                       n_sequences=args.n_valid, use_pls=args.use_pls)
    print(f"train {X_train.shape}  valid {X_valid.shape}")

    n_input = X_train.shape[1]
    model = CausalTCN(n_input=n_input).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = weighted_mse_loss if weighted_loss else nn.MSELoss()

    n_epochs = args.epochs
    batch_size = 10
    n_train = X_train.shape[0]

    X_valid_d = X_valid.to(DEVICE)
    Y_valid_d = Y_valid.to(DEVICE)

    best_score = -1.0
    best_state = None

    t_start = time.time()
    for epoch in range(n_epochs):
        model.train()
        perm = torch.randperm(n_train)
        total_loss = 0.0
        for b in range(0, n_train, batch_size):
            idx = perm[b:b + batch_size]
            xb = X_train[idx].to(DEVICE)
            yb = Y_train[idx].to(DEVICE)
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred[:, :, WARMUP:], yb[:, :, WARMUP:])
            loss.backward()
            opt.step()
            total_loss += loss.item() * xb.shape[0]
        sched.step()
        train_loss = total_loss / n_train

        model.eval()
        with torch.no_grad():
            pred_v = model(X_valid_d)
            val_loss = loss_fn(pred_v[:, :, WARMUP:], Y_valid_d[:, :, WARMUP:]).item()
            p0 = pred_v[:, 0, WARMUP:].reshape(-1).cpu().numpy()
            y0 = Y_valid_d[:, 0, WARMUP:].reshape(-1).cpu().numpy()
            p1 = pred_v[:, 1, WARMUP:].reshape(-1).cpu().numpy()
            y1 = Y_valid_d[:, 1, WARMUP:].reshape(-1).cpu().numpy()
            corr0 = np.corrcoef(p0, y0)[0, 1]
            corr1 = np.corrcoef(p1, y1)[0, 1]
            score = (corr0 + corr1) / 2

        is_best = score > best_score
        if is_best:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(f"epoch {epoch+1}/{n_epochs}  train_loss={train_loss:.4f}  "
              f"val_loss={val_loss:.4f}  val_corr_t0={corr0:.4f}  val_corr_t1={corr1:.4f}  "
              f"{'*best*' if is_best else ''}  ({time.time()-t_start:.1f}s elapsed)", flush=True)

    torch.save({"state_dict": best_state, "n_input": n_input, "use_pls": args.use_pls,
                "best_val_score": float(best_score)}, ARTIFACTS_DIR / args.out)
    print(f"\nbest val score (mean corr) = {best_score:.4f}")
    print(f"wrote {ARTIFACTS_DIR / args.out}")


if __name__ == "__main__":
    main()
