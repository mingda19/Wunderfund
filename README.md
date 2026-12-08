# Wunder Fund: Alpha Connectome

My work for the Wunder Fund Alpha Connectome competition (2026): predicting two indicators of future price movement (`t0`, `t1`) from order book and trade data. I finished in the top 15%.

## The problem

- 212M training rows, 112 features, 10,607 sequences of 20,000 steps. It does not fit in 16GB of RAM.
- Inference on 1 CPU core, 60 minutes for the whole test set.
- Metric: weighted Pearson correlation (WP), computed per sequence. Higher is better.

## What I learnt

- **Stream everything.** Statistics, PCA and training read from disk one chunk at a time. Each Parquet row group is one sequence.
- **O(1) inference.** Giving each TCN layer a ring buffer, instead of recomputing the full window, took latency from 1,141µs to 64µs per row with matching outputs.
- **PCA is blind to the target.** The first component held 13.5% of variance, but the most predictive one held 1.6%. PLS compressed far better for linear prediction.
- **A useful ensemble needs different errors.** Blending LightGBM into the TCN moved WP from 0.6087 to 0.6088, even with the blend weight tuned on the 50 sequences it was scored on.
- **Most levers were flat.** See the table below.

## Results on the full validation set

Trained on all 10,607 sequences, scored on all 1,873 validation sequences. All use batch size 16 and peak learning rate 2e-3. The validation set also selected the best epoch, so these are not blind scores.

| Run | Layers x channels | What differs | Best WP |
|---|---|---|---:|
| [full_training](experiments/full_training/) | 7 x 48 | Reference recipe (Adam, cosine annealing) | 0.6245 |
| full_training | 9 x 48 | Deeper, 30 epochs | 0.6255 |
| full_training | 8 x 64 | Deeper and wider | 0.6259 |
| full_training | 8 x 48 | 20 extra PLS input channels | 0.6251 |
| [experiment_1](experiments/experiment_1_training/) | 7 x 64 | Per-sequence loss, flat-then-cosine LR | 0.6259 |
| experiment_1 | 8 x 64 | Same, one more layer | 0.6268 |
| [experiment_2](experiments/experiment_2_training/) | 7 x 48 | Auxiliary target-scale head | 0.6252 |
| [experiment_3](experiments/experiment_3_training/) | 7 x 48 | Seeds 1 and 2 | 0.6241, 0.6241 |
| [experiment_4](experiments/experiment_4_training/) | 7 x 48 | AdamW, weight decay 0.01 | 0.6239 |
| [experiment_5](experiments/experiment_5_training/) | 7 x 48 | Skip connections | no recorded run |
| [experiment_6](experiments/experiment_6_training/) | 7 x 48 | Weighted Huber loss | no recorded run |

The reference recipe scored 0.6414 on the public leaderboard. Experiment 1 scored worse there despite the highest local number, so small local gains were not reliable.

## Layout

| Path | Contents |
|---|---|
| [eda/](eda/) | Analysis, PCA/PLS/Lasso, LightGBM, TCN model and streaming inference. Findings in [notes.md](eda/notes.md) |
| [experiments/](experiments/) | One training script and write-up per experiment |
| [solution/](solution/) | Numpy-only streaming inference for submission |

## Running it

No competition data or data-derived files are committed (statistics, figures, logs, weights). The write-ups quote summary results only. The organisers' starter pack is not included either. Place its `utils.py` in the repo root and its Parquet files in `datasets/`.

```bash
pip install -r requirements.txt

# 1. Feature means and standard deviations (training needs the first, some EDA scripts the second)
python eda/scripts/streaming_stats.py --file train --out train_full_stats
python eda/scripts/streaming_stats.py --file valid --out valid_full_stats

# 2. Train (the committed constants are the 8-layer, 64-channel, 30-epoch run)
python experiments/full_training/train_TCN.py

# 3. Export weights: writes <run_name>_best_numpy.npz next to the checkpoint
python experiments/full_training/extract_numpy_weights.py experiments/full_training/runs/<run_name>_best.pt

# 4. Write solution/standardization.npz from step 1
python -c "
import sys, json, numpy as np; sys.path.insert(0, 'eda/scripts')
from common import TABLES_DIR, FEATURE_COLUMNS
s = json.loads((TABLES_DIR / 'train_full_stats.json').read_text())['stats_need_prediction_rows']
m = np.array([s[c]['mean'] for c in FEATURE_COLUMNS]); d = np.array([s[c]['std'] for c in FEATURE_COLUMNS])
np.savez('solution/standardization.npz', mean=m, std=np.where(d < 1e-8, 1.0, d))
"
```

Then copy `<run_name>_best_numpy.npz` into `solution/`, point `_load_weights()` in `solution.py` at it, and run `python solution/solution.py --validation datasets/valid.parquet`.

Some analysis scripts need earlier outputs, such as the sequence samples from `sample_sequences.py`. Training scripts are configured by constants at the top of each file and were run on an Apple M4 (MPS).
