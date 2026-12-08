# Experiment 2: auxiliary target-scale head

**Idea.** Within a sequence, targets are multiples of a step size that features `a5` and `a7` correlate with (0.65 and 0.74, see [notes](../../eda/notes.md) §9). A second head predicts `log(step_size)` so the shared layers learn scale. Loss is `main + 0.1 * auxiliary`.

**Deployment.** The extra head is stripped from the saved checkpoint, so inference is unchanged.

**Result.** Local WP 0.6252 against 0.6245 for the reference: no meaningful difference.
