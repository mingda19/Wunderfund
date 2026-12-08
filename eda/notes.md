# Alpha Connectome — Phase 1 & 2 EDA notes

Scope: full-pass streaming statistics over train (212M rows) and valid (37M
rows), a 150/200-sequence in-memory sample from each for distribution/plot
work, an index-ordering investigation, and a first factor-model comparison
(PCA vs. domain-informed compression). All scripts in `eda/scripts/`,
outputs in `eda/outputs/`, reusable artifacts in `eda/artifacts/`.

> **Note:** `eda/outputs/` and `eda/artifacts/` are not committed to this
> repository, because they are derived from competition data. References to
> files in those folders point to files that the scripts in `eda/scripts/`
> regenerate.

## 1. Data cleanliness

- **Zero NaN/Inf** across all 112 features and both targets, in both the
  full train (211,089,907 `need_prediction` rows) and full valid
  (37,274,573 `need_prediction` rows) passes. No imputation needed.
- No extreme sentinel values found in the feature columns (min/max all in
  sane ranges — see `outputs/tables/{train,valid}_full_stats.json`).
- Train vs. valid feature distributions are broadly consistent — the
  largest mean shifts (z-scored by train std) are ~0.45σ on a handful of
  `i1_v*` volume columns; nothing alarming.
- **Targets do shift somewhat**: train `t0`/`t1` have heavier tails (min/max
  out to ±125/±180) and slightly higher std (~1.01 vs ~0.90) than valid.
  Since the metric clips to [-2, 2] this mostly affects sample weighting,
  not scoring range, but it's worth remembering valid may under-represent
  the most extreme moves seen in train.
- Targets are **not smooth/unimodal** — histogram shows a large spike near 0
  plus several secondary discrete-looking spikes (see
  `outputs/figures/target_distributions.png`). Worth investigating further
  before assuming a plain Gaussian/regression loss is optimal (e.g. check
  whether spikes correspond to a small number of repeated raw values —
  possibly a quantized or ratio-derived target).

## 2. Feature-target correlation (linear, full valid pass)

Top raw single-feature correlations are modest (~0.24 max) — this is a hard
problem, no single feature dominates. See
`outputs/figures/top_correlation_t0.png` / `top_correlation_t1.png`, full
numbers in `outputs/tables/valid_full_stats.json` →
`correlation_need_prediction_rows`. Rankings are directionally stable
between train and valid (checked top-10 by hand), so this isn't a sampling
artifact.

t0 is driven mostly by `i0` bid-price-block features; t1 is driven mostly
by `i0` ask-price-block features (asymmetric — worth remembering when
designing model inputs/heads).

## 3. Major finding: the p-index is a *fixed, global* depth-rank permutation

The docs warn "index is an identifier, not a depth level." We confirmed
this precisely with `index_order_check.py` + `canonical_order.py`:

- For each price group (bid/ask, `i0`/`i1`), the pairwise dominance matrix
  `P(col_a > col_b)` is almost a clean 0/1 permutation matrix (not random —
  see `outputs/figures/index_order_i0_bid_price.png`), meaning **there is a
  fixed depth ordering hiding behind the scrambled column names.**
- That recovered order is **identical for `i0` and `i1`** (e.g. both bid
  groups sort in the same sequence; the order itself is omitted here) and
  consistent across every sequence checked — this is a single global
  anonymization permutation, not a per-sequence one.
- Only 1–2 adjacent pairs per group are "fuzzy" (~85–99% consistent rather
  than 100%) — consistent with genuinely adjacent price levels that
  occasionally swap rank, not a data quality problem.
- Reconstructing "best bid" / "best ask" from the recovered order gives two
  clean, well-separated, non-crossing bands, exactly as real top-of-book
  quotes should look — see
  `outputs/figures/example_sequence_reconstructed_bbo.png`. **This is a
  strong sanity check that the recovered order is correct.**
- **Volume-like features (`v*`) are much weaker** — pairwise confidences
  mostly sit in the noisy 0.5–0.65 range. A rank recovered from the mean is
  not reliable at the row level for volumes, so don't trust a "sorted
  volume ladder" the same way. Order-invariant aggregates (sum/mean/std/max)
  are the safer feature-engineering choice there.
- **Trade volume (`dv0..dv3`) looks inverted/heavy-tailed** relative to its
  mean-sort order (all adjacent "ascending" probabilities are ~0.06–0.15,
  i.e. consistently the *opposite* of what the mean would suggest) — this
  smells more like a **recency index** (most-recent-trade vs. older trades)
  than a depth index. Treated as aggregates here; worth a dedicated look
  before trusting any specific dv column semantically.

Artifact: `eda/artifacts/canonical_order.json` (per-group recovered order +
per-adjacent-pair confidence). Any future feature-engineering script should
import this rather than re-deriving it.

## 4. Feature redundancy

Raw 112x112 correlation matrix (`outputs/figures/raw_feature_correlation_matrix.png`):
clear block structure — `i0` price+volume forms one dense block, `i1`
price+volume another, trade features their own small blocks, `a0..a7`
mostly independent except a couple of correlated pairs. Redundancy is
*moderate*, not extreme: median "max correlation with any other feature" is
0.585, only 1.8% of features have a near-duplicate (>0.95 corr). This means
compression to ~40–65 dimensions is reasonable, but don't expect the true
signal to live in, say, 10 components.

## 5. Factor model comparison: PCA vs. domain-informed compression

Two approaches, both producing a linear/cheap-to-apply-at-inference feature
set (relevant since inference is 1-CPU-core, single mat-vec either way):

**(a) Domain-informed (`domain_features.py`)** — uses the canonical order
from §3: best/worst quote, ladder range/mean/std per price group (order
recovery is reliable here) + order-invariant aggregates for volume/trade
groups (order recovery unreliable there) + explicit spread/mid features.
112 raw → **65 features**. Top correlations to t0/t1 **match or exceed**
the best raw single-column correlations (e.g. `i0_ask_price_mean`:
corr_t1 = +0.284 vs. best raw single feature for t1 at −0.201), despite
using roughly half as many dimensions. See
`outputs/tables/domain_feature_correlation.json`.

**(b) Statistical PCA (`factor_pca.py`)** — streaming `IncrementalPCA` fit
over the *full* standardized train set (out-of-core, 211M rows, one pass,
~11 min). 40 components explain 81.2% of variance (5→36%, 10→49%,
20→64%). See `outputs/tables/pca_component_correlation.json`.

**Result: domain features win.** Best single PCA component correlation is
0.189 (t0, `pc14`) / 0.240 (t1, `pc14`) — both *below* the best domain
feature (0.212 / 0.284) despite PCA using fewer dimensions (40 vs 65).
More importantly, **predictive signal is not concentrated in the
high-variance components**: `pc0` carries 13.5% of total variance but only
corr_t0 = 0.026 / corr_t1 = −0.220, while the most target-correlated
component (`pc14`) carries just 1.6% of variance. This is the classic
PCA-for-supervised-tasks trap — PCA optimizes for reconstructing variance,
not for predicting the target, so truncating to "top-k by variance" risks
silently discarding predictive directions. **Recommendation: prefer the
domain-informed features (or a supervised projection like PLS) over plain
PCA for this dataset** if the goal is a compact model input; PCA remains
useful as a redundancy/sanity-check tool, not as the primary compression
method.

## 6. Phase 2 redo: supervised projection (PLS) + sparse selection (Lasso)

PCA and the hand-crafted domain features are both *unsupervised* — neither
knows about t0/t1 while being built. Redid Phase 2 with two supervised
alternatives, fit on the ~4M-row train sample, scored on a fully separate
~3M-row valid sample (`pls_projection.py`, `lasso_selection.py`):

**PLS (`sklearn.cross_decomposition.PLSRegression`, 40 components, joint
[t0,t1] target)** — components are ordered by covariance with the target
by construction, and it shows: a plain linear regression on the top **20**
PLS components reaches **R²=0.127 (t0) / 0.237 (t1), corr=0.358 (t0) /
0.506 (t1)** on held-out data — well above both PCA's best single
component (0.19/0.24) and the domain features' best single feature
(0.21/0.28). k=40 is very slightly *worse* than k=20 (mild overfitting past
~20 components). **This is now the strongest linear feature-compression
result and the clear winner of the Phase 2 comparison** — see
`outputs/tables/pls_component_correlation.json`, projection saved to
`artifacts/pls_model.npz` (single mat-vec, cheap at inference like PCA).

**MultiTaskLasso feature selection** — alpha swept on a log grid,
`outputs/tables/lasso_feature_selection.json` (run took ~40 min: coordinate
descent converges slowly given how correlated the raw features are, per
§4 — expected, not a bug).

Result: **held-out correlation degrades monotonically as regularization
increases** — best alpha is the smallest tried (0.0001), keeping all 112
features active at corr_t0=0.359 / corr_t1=0.500. There's no sparse subset
that matches the full-feature fit; by alpha=0.035 (22 active features)
correlation has already dropped to 0.302/0.452. **Takeaway: most of the 112
raw features carry at least some independent linear signal** — consistent
with §4's "moderate, not extreme" redundancy finding — so Lasso is more
useful here as a *graceful degradation curve* (e.g. if a faster submission
needs fewer input features, alpha≈0.017 keeps 52 features for
corr_t0=0.338/corr_t1=0.433, a modest quality trade for roughly half the
feature-computation cost) than as a way to find a small "true" feature set.
Top-weighted features (`i0_p3`, `i1_p3`, `i0_p0`, `i1_p0`, `i0_p21`) line up
with §2's raw-correlation ranking and §3's canonical-order findings — `p3`
and `p0` are exactly the "flip-prone" adjacent bid-price pair identified
there.

Also a useful cross-check: **Lasso's near-zero-alpha fit (0.359/0.500) and
PLS's 20-component fit (0.358/0.506) land in almost the same place** — both
are approaching the best achievable *linear* fit on these features from
different directions (OLS-like vs. supervised-compression), which is a good
consistency signal that ~0.36/0.50 correlation is roughly the linear
ceiling here. Getting materially past that requires either nonlinearity
(TCN/LightGBM) or temporal state (TCN) — see §7.

## 7. Phase 3: TCN vs. LightGBM bake-off (preliminary, small-scale)

Built a shared, subset-capable local evaluator (`eval_harness.py`) that
reuses the competition's own `BlockAccumulator`/`weighted_pearson` from
`utils.py`, so these numbers are the *actual* WP metric, not a proxy
correlation. Both models trained on 120–150 train sequences (not the full
10,607) and scored on 50 valid sequences **held out from both models' own
early-stopping/validation** (sequences 30–79 of `valid_sample.parquet`) —
`run_bakeoff_eval.py`, results in `outputs/tables/phase3_bakeoff_results.json`.

- **LightGBM** (`train_lightgbm.py`) — two `LGBMRegressor`s (t0, t1) on the
  65 domain features + 20 causal-EMA features (`feature_transform.py`,
  fast/slow EMA + diff + EMA-vol at spans 20/200, all O(1)-per-step and
  numerically verified to match the offline vectorized computation exactly).
  **WP = 0.379** (t0=0.362, t1=0.396).
- **TCN** (`tcn_model.py`, `train_tcn.py`) — causal dilated Conv1d, 7
  layers, dilations 1..64, receptive field 255 steps, 48 channels (64K
  params), trained directly on standardized raw 112 features, 15 epochs,
  ~67s on MPS. **WP = 0.546** (t0=0.526, t1=0.567) — closing in on the
  baseline GRU's 0.5896 with a fraction of the data/tuning.

**TCN clearly wins on quality** in this preliminary test, consistent with
the original architecture recommendation (stateful sequence models > GBM
on hand-engineered features for this task) — and it got there with under
1.5% of the training sequences and one minute of training. With the full
10,607-sequence train set, more epochs, and a wider/deeper net, TCN
plausibly beats the baseline.

**But — critical finding — neither model's current inference implementation
fits the 60-minute / 1-vCPU submission budget:**

| Model | Latency/row | Projected full-test-set time | Budget (60 min) |
|---|---:|---:|---:|
| LightGBM | 265.5 µs | 165.8 min | **2.8x over** |
| TCN | 1141.1 µs | 712.4 min | **11.9x over** |

For reference, the baseline ONNX GRU processes the full valid set
(37.46M calls) in ~12 min ⇒ ~19 µs/call — both of these naive
implementations are 14x (LightGBM) and 59x (TCN) slower than that per call.
The bottleneck in both cases is **not** the model itself:
- LightGBM: the domain-feature + EMA transform is pure Python/numpy doing
  many tiny array operations per row; each has high fixed overhead
  relative to its size. Rewriting it with scalar Python floats instead of
  numpy micro-arrays should recover most of this.
- TCN: every step currently reruns a *full* forward pass over the whole
  255-step window in eager PyTorch (7 conv layers + weight-norm + padding,
  all with Python dispatch overhead). The fix is genuine incremental
  (WaveNet-style) streaming inference — cache each layer's needed past
  activations and do an O(1) update per step instead of O(RF) — plus
  likely exporting to ONNX (as the baseline does) to cut Python overhead
  entirely. This is exactly the caveat flagged before Phase 3 started:
  windowed replay without incremental caching doesn't fit the budget.

**Conclusion: TCN is the right architecture to pursue, but it (and the
LightGBM feature pipeline) need a real inference-optimization pass — ONNX
export + incremental causal-conv caching for TCN, scalar feature code for
LightGBM — before either is submission-viable.** This is the natural next
step.

## 8. Phase 4a: inference optimization — both models now fit the 60-min budget

Root-caused and fixed both latency problems from §7 (`feature_transform_fast.py`,
`tcn_streaming.py`, verified numerically against the original implementations
before trusting them — max diff ~1e-14 for LightGBM's features, ~7e-7 for
the TCN, both pure floating-point noise, not an approximation):

- **LightGBM**: the bottleneck was ~100+ tiny numpy calls/row in the domain+EMA
  feature transform (each with fixed Python/numpy dispatch overhead that
  dominates at this size), not the tree lookup. Rewrote it as a single
  numba-JIT'd function operating on a once-computed permutation of the raw
  112 array into fixed, compile-time-known slices. **265.5µs → 34.8µs/row
  (7.6x)**. Projected full-test time: **21.7 min** (was 165.8 min) — now
  comfortably inside budget.
- **TCN**: the bottleneck was rerunning a *full* 255-step causal-conv
  forward pass in eager PyTorch on every single row. Replaced with true
  incremental (WaveNet-style) streaming inference (`tcn_streaming.py`):
  each layer keeps a small ring buffer of just its own required past
  inputs (2d+1 for dilation d) and does an O(1) update per step instead of
  recomputing the whole window — exactly the fix flagged as necessary
  before Phase 3 even started. **1141µs → 63.6µs/row (18x)**. Projected
  full-test time: **39.7 min** (was 712.4 min) — fits, but with less
  margin than LightGBM (~33% headroom vs. test-set-size assumptions); if
  the real test set is meaningfully larger than valid's 1,873 sequences,
  or the model grows (more layers/channels in the scale-up below), this
  will need revisiting.

Both models reproduce **exactly** the pre-optimization WP scores (LightGBM
0.3794 vs. 0.3793, TCN 0.5462 vs. 0.5462) — the optimization changed only
speed, not the math. Updated `lightgbm_predict_model.py` and
`tcn_predict_model.py` to use the fast paths; `phase3_bakeoff_results.json`
now holds the optimized numbers.

## 9. Phase 4b: targets are per-sequence quantized, and `a5`/`a7` predict the step size

Followed up on §1's "targets are spiky/multi-modal" observation — the
explanation is much more specific and useful than generic non-Gaussianity:

- **Within a single sequence, `t0` only takes a small number of distinct
  values** (a few dozen per sequence in the sequences checked), landing almost
  exactly on an arithmetic grid: multiples of a per-sequence step size
  (`k * step`, small integer k, so the values are evenly spaced around 0).
  ~20% of all `t0`/`t1` values are exactly 0.0 (k=0).
- **`t0` and `t1` share the exact same step size within a sequence** (in the
  sequences checked, step0 = step1) — strong evidence both targets come
  from the same underlying discretization (likely the instrument's price
  tick size or a per-sequence volatility normalizer).
- **The step size itself varies only sequence-to-sequence** (only 4 distinct
  values seen across the 150-sequence sample) — this is *why* the global marginal distribution in §1 looked
  spiky/multi-modal: it's many sequences' distinct discrete grids stacked
  on top of each other, not evidence of some exotic global target
  distribution.
- **`a5` (corr=0.653) and especially `a7` (corr=0.735) with the per-sequence
  step size** — two of the eight anonymized "additional" features appear to
  directly encode (or closely track) the tick-size/normalization constant
  the targets are built from. `a3`/`a4` show weaker but non-trivial
  correlation too (0.19/0.34).

**Why this matters for modeling**: this reframes t0/t1 prediction as
(approximately) *integer tick-count × a mostly-known-from-`a5`/`a7`
per-sequence scale*, rather than free-form continuous regression. Possible
follow-ups (not yet implemented; a design decision that is still open): (a) a two-head model predicting scale and
tick-count separately, (b) an ordinal/classification loss over tick counts
instead of plain MSE, (c) at minimum, feeding `a5`/`a7` with more weight or
as an explicit "scale" input rather than treating them as generic features.
Left the current TCN/LightGBM on plain MSE for the scale-up below to keep
this a controlled, one-variable-at-a-time change — worth flagging for a
dedicated follow-up pass.

## 10. Phase 4c: scaled-up TCN (more data + weighted loss) beats the baseline

Retrained the TCN with two additive changes from the Phase 3 version:
**4x more training sequences** (600 vs. 150, fresh sample via
`sample_sequences.py --file train --n-sequences 600 --out train_sample_large`)
and a **weighted MSE loss** mirroring the WP metric's own
`|clip(target,-2,2)|` weighting (`weighted_mse_loss` in `train_tcn.py`,
`--weighted-loss` flag) — deliberately *not* touching the quantization
finding from §9 yet, to keep this a controlled comparison. 25 epochs
(~272s on MPS). Validation Pearson correlation plateaus/overfits slightly
past epoch ~9-10 (train loss keeps falling, val corr wanders 0.32-0.35) —
worth adding proper checkpoint-on-best-val / early stopping next time
rather than just taking the final epoch.

**Result on the actual WP metric** (same 50 held-out sequences,
`run_bakeoff_eval.py` protocol): **WP = 0.6087** (t0=0.586, t1=0.632) —
up from 0.546, and **now above the baseline GRU's 0.5896.** Interesting
that the gain here (+0.063 WP) is proportionally larger than the modest
gain in flat Pearson correlation on pooled rows (~0.30→0.33) — WP is
computed *per-sequence* and weighted toward large-magnitude moves, which
is exactly what the weighted loss optimizes for, so it likely helped more
than the 4x data alone would have. Still runs at the same 63.6µs/row (the
loss function and training-set size don't affect inference architecture),
so the budget projection (~39.7 min) is unchanged.

**Promoted this model**: `artifacts/tcn_model.pt` now holds the v2
(scaled-up, weighted-loss) weights; `tcn_model_v2.pt` kept alongside as a
named checkpoint. `tcn_predict_model.py` requires no changes since it
always loads `tcn_model.pt`.

## 11. Phase 5: PLS-on-TCN + GBM ensemble — both investigated, neither adopted

The organizers updated the public baseline to **0.617052 WP** (was
0.589595), so the target moved. Ran two more fine-tuning experiments on top
of §10's scaled-up TCN, per `solution/MODEL.md` (the
submission-package doc, written for this decision) — full numbers there,
summary here:

- **PLS factor-compression layered onto TCN input** (112→132 channels,
  20 PLS components from §6): WP 0.6087→0.6100 (+0.0013, noise) but
  latency +51% (63.6→96.0µs/row), projected full-test time 59.9 min —
  essentially zero budget margin left. **Not adopted** — reverted to raw
  112-dim input.
- **LightGBM fine-tuned** (600 seq, WP-weighted `sample_weight`):
  standalone WP 0.379→0.444, a real improvement in its own right.
- **TCN+LightGBM ensemble**, blend weight grid-searched against actual WP
  on the 50 held-out sequences (`run_ensemble_search.py`): best blend
  WP=0.6088 vs. pure-TCN WP=0.6087 — **noise-level difference**, optimal
  weight is ~100% TCN. **Not adopted** — LightGBM's domain+EMA features are
  a strict summary of what the TCN already sees directly, so there's no
  independent error structure for an ensemble to exploit. Documented in
  `MODEL.md` including *why*, since a differently-sourced GBM (e.g. one
  built around the `a5`/`a7` quantization signal) would be a more
  promising ensemble partner than the current one.

**Current status: 0.6087 WP (held-out), 0.6050 (full 150-seq sample via
the real `ScorerStepByStep`) — still ~0.01 below the updated 0.617052
baseline.** Packaged as a runnable, self-contained (numpy-only inference)
`PredictionModel` at `solution/solution.py` +
`tcn_weights_numpy.npz` + `standardization.npz`, verified to reproduce the
dev-harness WP exactly through the real competition scorer interface. The
full validation can be run with `python solution.py --validation datasets/valid.parquet` from
that folder for the authoritative full-1,873-sequence number (~40 min
projected). Biggest untried levers for closing the remaining gap: full
10,607-sequence training (only 600 used so far) and the §9 quantization
finding — both listed in `MODEL.md`'s gaps section.

## Next steps (Phase 6+)

1. **Full 10,607-sequence training** — only 600 used so far; TCN trains
   fast (~4.5s/epoch/150 seq on MPS) and inference has ~20 min of budget
   headroom (39.6 of 60 min used), so both data scale and model size have
   room to grow.
2. **Exploit the §9 quantization finding** (`a5`/`a7` predict the
   per-sequence target step size at corr 0.65/0.74) — likely the single
   biggest remaining lever; worth a dedicated design pass (two-head
   scale/tick-count model, or feeding `a5`/`a7` more directly) rather than
   a quick bolt-on.
3. Sweep TCN width/depth now that there's latency headroom to spend.
4. Run the full (not 50-sequence-subset) validation pass via
   `solution/solution.py --validation datasets/valid.parquet`
   to get the authoritative number against the current 0.617052 baseline.
5. If a genuinely differently-sourced second model shows up (not another
   view of the same raw features), revisit ensembling — §11 showed the
   current LightGBM doesn't diversify TCN's errors, not that ensembling
   itself is a dead end.
