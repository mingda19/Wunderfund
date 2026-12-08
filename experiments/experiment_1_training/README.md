# Experiment 1: per-sequence loss, extra layer, delayed LR decay

**Idea.** Target scale differs between sequences, and a pooled loss lets large-scale sequences dominate, while the metric weights every sequence equally. `wp_aligned_loss` normalises within each sequence and target before averaging.

**Also changed.** Deeper and wider networks, and a learning rate held flat for 8 epochs before cosine decay.

**Result.** Local WP 0.6259 (7 layers) and 0.6268 (8 layers), both 64 channels. The public leaderboard score was worse than the reference recipe.

**Lesson.** Several changes were bundled, so the cause could not be isolated. Later experiments change one thing at a time.

**Traps found along the way.**
- PyTorch's `SequentialLR` switched one epoch later than expected, so the milestone is `LR_FLAT_EPOCHS - 1`.
- The weight extraction used a hardcoded dilation list, silently dropping layers from deeper models. It now reads each layer's own dilation.
