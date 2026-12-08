# Experiment 4: weight decay

**Idea.** Training loss kept falling after validation plateaued, a sign of mild overfitting.

**Change.** `Adam` to `AdamW` with weight decay 0.01. Nothing else.

**Result.** Local WP 0.6239 against 0.6245 for the reference: no meaningful difference.
