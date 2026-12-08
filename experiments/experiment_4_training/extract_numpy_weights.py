"""Convert a train_TCN.py checkpoint into the pure-numpy weight format that
solution/solution.py reads. Inference then needs no torch: the streaming
forward pass is reimplemented in plain numpy (see eda/scripts/tcn_streaming.py).

Usage (run from this experiment folder):
    python3 extract_numpy_weights.py runs/<checkpoint>_best.pt

Writes <checkpoint_stem>_numpy.npz next to the checkpoint. To deploy the
model, copy that file into the repo's solution/ folder together with
standardization.npz (it does not depend on the training run, so the copy
already in solution/ can be reused). Then point solution.py's
_load_weights() at the new filename.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

def _find_eda_scripts():
    """Walk up from this file's location to find eda/scripts/common.py.

    Works from any nesting depth, so this folder can be moved."""
    for ancestor in Path(__file__).resolve().parents:
        candidate = ancestor / "eda" / "scripts"
        if (candidate / "common.py").exists():
            return candidate
    raise RuntimeError(
        "could not find eda/scripts/common.py in any parent directory of "
        f"{Path(__file__).resolve()}. The repo's eda/ folder must be an ancestor of this file."
    )


EDA_SCRIPTS = _find_eda_scripts()
sys.path.insert(0, str(EDA_SCRIPTS))

from tcn_model import CausalTCN  # noqa: E402
from tcn_streaming import _extract_weights  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", help="path to a train_TCN.py checkpoint (_best.pt or _latest.pt)")
    ap.add_argument("--out", default=None, help="output .npz path (default: <checkpoint_stem>_numpy.npz)")
    args = ap.parse_args()

    ckpt_path = Path(args.checkpoint)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
        n_input = ckpt["n_input"]
        config = ckpt.get("config", {})
        n_channels = config.get("n_channels", 48)
        dilations = tuple(config.get("dilations", (1, 2, 4, 8, 16, 32, 64)))
        print(f"checkpoint metadata: n_input={n_input}  n_channels={n_channels}  "
              f"dilations={dilations}  use_pls={ckpt.get('use_pls')}  "
              f"epoch={ckpt.get('epoch')}  best_score={ckpt.get('best_score')}")
    else:
        raise ValueError(
            "expected a train_TCN.py checkpoint dict with a 'state_dict' key; "
            "a raw state_dict is not supported by this script")

    model = CausalTCN(n_input=n_input, channels=n_channels, dilations=dilations)
    model.load_state_dict(state_dict)
    model.eval()

    layers, head_w, head_b = _extract_weights(model)

    save_dict = {"head_w": head_w, "head_b": head_b, "n_layers": len(layers)}
    for i, layer in enumerate(layers):
        save_dict[f"w{i}"] = layer["w"]
        save_dict[f"b{i}"] = layer["b"]
        save_dict[f"dilation{i}"] = layer["dilation"]
        if layer["dw"] is not None:
            save_dict[f"dw{i}"] = layer["dw"]
            save_dict[f"db{i}"] = layer["db"]
        else:
            save_dict[f"dw{i}"] = np.array([])
            save_dict[f"db{i}"] = np.array([])

    out_path = Path(args.out) if args.out else ckpt_path.with_name(ckpt_path.stem + "_numpy.npz")
    np.savez(out_path, **save_dict)
    print(f"wrote {out_path}  ({len(layers)} layers, channels={n_channels})")
    print("\nnext: copy this file and standardization.npz into solution/, point "
          "solution.py's _load_weights() at the new filename, and re-run the "
          "ScorerStepByStep check (utils.py) before trusting the new numbers.")


if __name__ == "__main__":
    main()
