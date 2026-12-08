# Experiment 5: skip connections

**Idea.** Feed the head the sum of every layer's output, not only the last layer's.

**Status.** Implemented, with no recorded full run.

**Warning.** `CausalTCNSkip` has the same parameter names and shapes as `CausalTCN`, so its checkpoint loads into the plain model without error and gives different outputs. Do not use `extract_numpy_weights.py` and `solution.py` unchanged: streaming inference would need to sum the layer outputs.
