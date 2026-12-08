# Experiment 3: seed ensemble

**Idea.** The LightGBM blend failed because it saw the same information with less capacity. Identical TCNs from different seeds might make less correlated errors.

**How.** Run [train_TCN.py](train_TCN.py) once per seed, changing `SEED` and `RUN_NAME` together. [solution.py](solution.py) averages the members' streaming predictions.

**Result.** Seeds 1 and 2 each reached 0.6241 locally. No ensemble score is recorded.

**Cost.** Each member adds a full forward pass, which limits the 60-minute budget to about two.
