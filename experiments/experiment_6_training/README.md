# Experiment 6: weighted Huber loss

**Idea.** Targets are heavy-tailed (up to about ±180), so squared error may let a few rows dominate the gradient.

**Change.** Weighted MSE to weighted Huber (`HUBER_DELTA = 1.0`), same weights. Inference is unchanged.

**Status.** Implemented, with no recorded full run.
