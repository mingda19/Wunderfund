# Submission model

[solution.py](solution.py) loads the experiment 2 weights: 7 causal dilated conv layers (kernel 3, dilations 1 to 64, receptive field 255), 48 channels, two outputs. Inputs are the 112 features standardised with full training-set statistics.

## Inference

The forward pass is rewritten in numpy. Each layer keeps a ring buffer of only the past inputs it needs, so each step costs the same however long the receptive field is. It matched the batched PyTorch output to about 1e-6.

ONNX was not used: exporting the model's `forward()` would recompute the full window on every row, and the ring buffers would need to become explicit model inputs and outputs.

Only numpy is needed at inference.

[solution_PLS.py](solution_PLS.py) is the variant with 20 extra PLS channels. Its weights and projection are not committed.
