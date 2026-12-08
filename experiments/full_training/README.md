# Full-dataset training

[train_TCN.py](train_TCN.py) trains a causal TCN on all 10,607 sequences. It is the reference every experiment is compared against.

## Streaming

The training file is about 27GB, so each mini-batch reads `BATCH_SIZE` row groups (one sequence each) from disk, trains and discards them. Validation streams the same way and scores with the competition's own `BlockAccumulator`.

An earlier version validated with a pooled, unweighted Pearson correlation. It was a different statistic from the real metric and chose a checkpoint that scored worse on submission.

## Reference recipe

7 layers (dilations 1 to 64, receptive field 255), 48 channels, MSE weighted by `|clip(target, -2, 2)|`, Adam, cosine annealing, 15 epochs. Local WP 0.6245, public leaderboard 0.6414.

The constants currently in the script are for the 8-layer, 64-channel, 30-epoch run. Edit them to reproduce the reference.

Scores for the depth, width and PLS runs are in the [root README](../../README.md).

## Deploying a checkpoint

```bash
python extract_numpy_weights.py runs/<run_name>_best.pt
```

Copy the `.npz` into `solution/` and point `_load_weights()` at it.

Note: Apple's Accelerate BLAS can raise spurious `matmul` overflow warnings during inference. Outputs were checked against an independent computation.
