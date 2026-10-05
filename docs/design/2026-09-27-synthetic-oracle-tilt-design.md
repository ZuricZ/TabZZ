# Synthetic post-training with an oracle-regret tilt (design, 2026-09-27)

**Status:** draft for review.
**Context:** [`reports/2026-09-27-post-training-report.md`](../reports/2026-09-27-post-training-report.md)
explains why the real-data SFT tilt is closed and why this is next.

## 1. Question

Continue training the released TabICL-v2 **on synthetic data only**. Does weighting each
dataset by the paper's regret g = ℓ_θ − ℓ\*, with the paper's **Oracle** reference in place of
CatBoost, give a better model on real data than the same training with uniform weights?

**Why Oracle and not the Competitor (CatBoost).** On its own prior, the released model beats
CatBoost on essentially every dataset, so the Competitor regret is ~0 and the tilt has no
signal. On synthetic data the generator is known, so the Oracle reference in the paper (§
"Reference predictors and regret") can be computed.

**The uncertainty angle.** Both losses are CRPS of a full predictive distribution, and the
oracle's predictive distribution *is* the true noise distribution of y. So:
- On a noisy dataset where the model's uncertainty is right, the model and the oracle pay the
  same floor, and g ≈ 0.
- Where the model's spread is wrong (overconfident or too wide), g is large, even if the mean
  is right.

The tilt therefore targets datasets where the model's uncertainty is wrong, not merely noisy
ones. That is the paper's anti-collapse argument, made computable.

## 2. Success criteria

Test: all 17 BeyondArena small-IID datasets, 3 folds, paired task-level statistics, 3 seeds.
Test is never used for selection.

1. **Primary:** tilt − uniform test CRPS < 0, with a 95% CI that excludes 0.
2. **Gate:** the uniform synthetic arm is not worse than the released model (diff ≤ 1 SE). If it
   fails, the tilt comparison is not interpretable, and we stop to rethink the recipe.
3. **Uncertainty, reported whichever way (1) comes out:** interval-coverage error at 50/80/95%
   and the PIT histogram, tilt vs uniform vs released.

## 3. The oracle reference

**Definition used (a stated deviation from the paper).** The paper's oracle conditions on the
test features x and the generator ψ. We condition on the dataset's **root causes** and ψ
instead:

    ℓ_orc(D) = mean over test rows i of CRPS(P_i, y_i),
    P_i = law of y_i given causes_i and ψ, estimated by re-drawing all of the generator's
          Gaussian noise M times, with causes, weights, trees and column choice held fixed.
          The realized dataset is a separate draw 0, so the M oracle draws are independent of y.

This is simulable by a forward pass; the paper's x-conditional oracle needs an inverse
problem. The two differ because x (noisy intermediate nodes) can carry information about the
noise on y's path that the causes do not, and vice versa. So neither oracle bounds the other
per dataset. Consequently:
- g can be negative. We clamp at 0, as in every existing arm.
- The paper text must name this oracle as the "cause-conditional oracle", not the
  x-conditional one.

**Estimator.** With M oracle samples Y_1..Y_M at a row with realized target y, use the fair
(unbiased) ensemble CRPS:

    CRPS_M(y) = (1/M) Σ_j |Y_j − y|  −  1/(2M(M−1)) Σ_{j≠k} |Y_j − Y_k|

- Computed in O(M log M) per row by sorting.
- The model's CRPS uses 999-level quantile quadrature. Both estimate the same quantity, and
  the quadrature bias should be far below the regret spread. A unit test checks that
  the two agree on a Gaussian.

**Target space.** Oracle samples go through the same affine as y. Reg2Cls standardizes y per
dataset, with mean and std taken from the realized y; there is no other transform of y in
regression. `standardize_like_y` from `decoupled-icl` does exactly this.

**Generators.**
- **MLP SCM.** Draw 0 is the plain upstream forward on (T, ·) tensors, bit-identical to
  `scm()` for the same seed. It fits every lazy layer (`StdScaleLayer` statistics over rows,
  `RandomScaleLayer` scale and bias) and draws the column choice (the indices of X and y).
  The M oracle draws then re-run the layers after the first on the fixed first-layer output,
  batched in chunks, reusing that fitted state and those columns; only the noise is new.
  Fitting the scalers on a stacked (draws, T, H) input would standardize across noise draws
  and corrupt the dataset. Here we keep the M samples, not their mean.
- **Tree SCM.** `TreeLayer.forward` fits its trees on random targets *inside every call*, so
  re-running it would change the function. An adapter wrapper (in `src/tabzz/adapters/`, never
  in `third_party/`) fits once on the first call and afterwards only predicts. The
  `GaussianNoise` layer is separate (`nn.Sequential(tree_layer, noise_layer)`), so later calls
  re-draw only the noise. Each draw after the first layer has different inputs, so this costs
  one predict per layer over all M·T rows. M is shared by MLP and tree datasets (one tensor
  per batch); the probe sets it, default 64.
- **Degenerate draws.** If a non-finite oracle sample appears in any row, the dataset is marked
  invalid for the reward (weight follows the existing `valid` mask). It is not dropped from the
  batch.

## 4. Components

| # | Unit | Where | Responsibility |
|---|---|---|---|
| 1 | Oracle sampling | `src/tabzz/adapters/oracle_samples.py` (new) | Given an un-run MLP or tree SCM and M: return (X_raw, y_raw, Y_orc_raw (T, M)), with fixed causes, weights, trees and indices. Contains the fit-once tree wrapper. |
| 2 | Batch field | `src/tabzz/interfaces/dataset.py` | `SyntheticBatch.y_oracle: Tensor \| None = None`, shape (B, T, M), in standardized target space. |
| 3 | Prior switch | `config/base.py`, `adapters/scm_factory.py`, `adapters/tabicl_prior.py` | `PriorConfig.oracle_samples: int = 0`. When > 0, regression generation goes through unit 1 and fills `y_oracle`. When 0, behaviour is bit-identical to today (test). |
| 4 | Reference | `src/tabzz/priors/baselines/oracle_mc.py` (new) + factory name `"oracle_mc"` | `OracleMCBaseline(Baseline)`: per-dataset fair ensemble CRPS over test rows → (B,); exposes `last_valid`. The name must not clash with the existing `reward="oracle"`, which means "zero floor" and is used by the uniform arms. |
| 5 | Matched batches (a check, not a fix) | `tests/test_unified_scheme.py` | Regression test: same seed ⇒ identical batch sequence in the uniform and tilt arms. Code reading (2026-09-27) shows neither the reward nor the adversary consumes the shared generator, so the arms already draw identical batches, and the ESS-0.9 divergence is trajectory sensitivity. The test pins that. |
| 6 | Calibration metrics | `src/tabzz/eval/tabarena/pipeline.py` | Per split, from the predicted quantiles: coverage of the central 50/80/95% intervals and the PIT values (binned counts). Written as extra CSV columns; CRPS is unchanged. |
| 7 | Diagnostics | `experiments/paper1/run_experiment.py` | Existing: tilted-step share and mean ESS. New: weighted vs unweighted mean of ℓ_orc (the noise level of chosen datasets) and of g, logged at `eval_every`. The tilt should prefer high g, not high ℓ_orc. |
| 8 | Configs | `experiments/paper1/configs.py` | Arms in §5. The uniform and tilt arms differ only in reward and adversary (test, as for the corpus arms). |

## 5. Protocol

Shared recipe:
- Released init, **full fine-tuning**, L2-SP γ = 0.003, AdamW, cosine schedule with warmup 100.
- Prior: `TabICLPrior` regression, MLP + tree mix as in pretraining, with `oracle_samples` on
  in **both** arms, so the data is identical.
- 16 datasets per batch (the ESS controller engaged only at ≥ 16 in earlier tests); dataset
  length set by the probe.
- Validation on the 7 OpenML-335 held-out tasks every 100 steps, patience 8, best checkpoint
  kept (step 0 included). Test on all 17 BeyondArena datasets.
- Cross-fitting on, ESS target 0.5 for the tilt (the audit spec default).

Steps:
1. **Timing probe (box, ~15 min).** 20 steps at dataset lengths {512, 1024} with M = 64 (MLP)
   and 32 (tree). Pick the largest length that runs in ≤ 4 s/step.
2. **lr probe (box, 1 seed).** Uniform arm at peak lr {1e-6, 3e-6}, chosen on **val**. If val
   never improves at either lr, try 3e-7 once. If that also fails, stop: the gate cannot pass,
   and the comparison is off.
3. **Main run.** `s_synth_uniform_full` and `s_synth_oracle_tilt_full` at the chosen lr, seeds
   0, 1 and 2, then eval and paired stats. The sweep driver (`g2_sweep.py`) is reused with
   `--config`.

A second reward (a direct miscalibration/PIT reward), a tree-free prior, and reshaping the
generator's continuous settings are out of scope for this spec.

## 6. Testing (CPU, fast; no GPU in the suite)

- **Oracle sampling:**
  - With the noise std forced to 0, all M samples equal y (both generators).
  - Mapping the realized draw to target space reproduces the generator's own y exactly.
  - The tree wrapper fits exactly once.
- **Fair CRPS:**
  - Matches the closed-form Gaussian CRPS for large M.
  - Matches `crps_from_quantiles` on the same Gaussian to within 1e-3.
- **Reference:** a model predicting the oracle distribution gets g ≈ 0; a point prediction gets
  g > 0.
- **Prior switch:** `oracle_samples=0` is bit-identical to the current prior for a fixed seed.
- **Matched batches:** under a fixed seed, the uniform and tilt schemes see identical first-k
  batches.
- **Configs:** the two arms differ only in reward and adversary.
- **Calibration:** coverage is 0.5/0.8/0.95 in expectation for quantiles from the true
  distribution.

## 7. Risks

- **Near-Bayes.** On its own prior, the released model is already close to optimal, so the
  tilt mostly shifts the effective prior, and transfer to real data is an empirical bet. The
  uniform arm is the control for "more synthetic training", and the tilt must beat it, not
  the released model.
- **Cost.** Every layer after the first runs on M + 1 draws, so generation costs about
  (M + 1)× the plain forward. The tree oracle costs one predict per layer over M·T rows.
  RandomFunctionActivation expands each value over 256 frequencies, so one pass over all
  M = 64 draws would need ~2.5 GB of scratch at T = 512 (5 GB at T = 1024). The oracle draws
  therefore run in chunks of 16. On CPU at T = 512, 8 datasets take ~9 s with M = 64 vs
  ~1.1 s without, at the same RSS. The probe reports seconds per batch and peak GPU memory.
  If generation dominates, lower M or generate batches in worker processes. M is recorded in
  the results.
- **Noisy reward.** The fair estimator is unbiased, but at M = 64 one row's oracle CRPS has
  an MC spread of ~0.12 (measured on a unit Gaussian). The per-dataset noise is ~0.12 over
  the root of the score rows. At T = 1024 there are ~250 cross-fitted score rows, so ~0.008.
  At T = 512 there are ~128 on average, so ~0.011, and ~25 when train_frac ≈ 0.9, so ~0.024.
  That is the size of the real-data regrets. The probe measures the released model's mean g
  on synthetic data; if g is not clearly above this noise, raise M or stop. The logged
  weighted-vs-unweighted ℓ_orc shows whether the tilt is chasing noise.
- **Clamp bias (a).** g = max(ℓ − ℓ_orc, 0) of a zero-mean MC error has a positive mean that
  grows with the error's size. That error grows with the dataset's noise. So clamped g is
  biased up on noisy datasets even at zero true regret, and the tilt leans toward them. Short
  datasets (high train_frac) add to it. Raising M shrinks it; the probe's MC-noise column
  sizes it.
- **Causal information gap (b).** In a causal SCM, X is a set of noisy downstream nodes and
  the causes carry more information than X. Then ℓ_orc can sit below the best loss any
  x-conditional predictor can reach, and g measures that gap, not learnable regret. The tilt
  could then prefer unlearnable datasets. Non-causal datasets (X = causes) have an exact
  oracle, and tree datasets are always non-causal. The probe splits mean g and share g > 0 by
  mlp causal / mlp non-causal / tree; a causal-only excess is the sign of (b). If it shows,
  restrict the reward to non-causal datasets or report the split.
- **Power.** 3 seeds detected ~0.0017 on this test set. An effect below ~0.001 will read as a
  null. Trajectory sensitivity (the ESS-0.9 finding) adds seed variance that more seeds, not
  code, would reduce.
