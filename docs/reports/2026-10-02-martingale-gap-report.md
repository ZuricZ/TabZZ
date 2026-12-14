# Martingale gap of TabICL-v2 regression (report, 2026-10-02)

Probe: `experiments/paper1/martingale_probe.py`. Raw results: `runs/martingale/` (run 1) and
`runs/martingale2/` (run 2), one JSON line per (task, n, repeat, rule, step).

## Summary

TabICL-v2's regression predictive is not a martingale: if you feed it its own predictions as new
rows, its forecasts drift. The drift exceeds the exactly-coherent null on every task. It costs
little for prediction: about 1% CRPS at n = 64, nothing from n = 256 up. The drift does not flag
badly predicted queries. Its risk lies in methods that chain the model's predictions over many steps,
such as martingale posteriors and autoregressive row generation. With TabICL's default settings,
most of the gap at n ≥ 1024 is mixed-precision (AMP) rounding noise. With AMP off, the true gap
shrinks steadily with n but stays 10–25× above the null.

## Context

A Bayesian predictive F_n(y | x; D_n) already accounts for every row it might see next. Draw a new
row from the model's own predictive (x' from the context rows, y' ~ F_n(· | x')), append it and
predict again. The average of the new predictives over many such draws must equal F_n:

    F_n(y | x*) = E[ F_{n+1}(y | x*; D_n ∪ {(x', y')}) ]

This is the martingale property (Fong, Holmes & Walker 2023). The martingale gap is how far the
average moves.

- PFNs are trained to approximate exactly such a Bayesian predictive. The gap is therefore a
  label-free measure of how far the model is from behaving like *any* Bayesian model. A zero gap
  does not mean the model is accurate: any coherent rule corresponds to some prior, possibly a bad one.
- Falck et al. (ICML 2024) used this check on LLM in-context learning.
- Martingale posteriors on PFNs assume a zero gap: Nagler & Rügamer (2025) and TabMGP (Ng et al.,
  ICML 2026). They get their uncertainty by running this resampling for hundreds of steps.
- Klötergens et al. (arXiv 2608.06004) test a different property: marginalization consistency
  across *columns* (integrating out another target column). They do not measure the row-wise
  martingale gap.

## Setup

- **Tasks:** 14 BeyondArena IID regression tasks. Tasks with more than 200 features were excluded
  because refits on them are CPU-bound (qsar_tid_11, santander_transaction_value).
- **Contexts:** n ∈ {64, 256, 1024} rows, 3 random contexts per n, 128 held-out query rows.
- **Model:** the released `TabICLRegressor` (8-member ensemble, fixed seed, deterministic) with 999
  quantiles.
- **Resampling:** 64 chains of 10 steps each. At step j the mixture F̄_j (the average over chains)
  is compared with F_n.
- **Null control:** conjugate Bayesian linear regression (Normal-Inverse-Gamma), which is an exact
  martingale. Run through the same pipeline, it gives the Monte Carlo and discretization floor of
  every statistic.

## Run 1: is there a gap?

Median TV(F_n, F̄_j) over tasks, on F_n's 20 equal-mass bins:

| n | TabICL step 1 | TabICL step 10 | Null step 1 | Null step 10 |
|---|---|---|---|---|
| 64 | 0.017 | 0.064 | 0.002 | 0.006 |
| 256 | 0.006 | 0.028 | 0.0006 | 0.0015 |
| 1024 | 0.018 | 0.023 | 0.0001 | 0.0003 |
| 1024, AMP off | 0.0025 | 0.0135 | 0.0001 | 0.0003 |

The default n = 1024 row is dominated by mixed-precision noise (see check 4). The "AMP off" row is
the clean measurement, from `runs/martingale_ampoff/`.

- TabICL's TV exceeds the null on every task at every n. Wilcoxon p = 1e-4 at n = 64 (14 tasks)
  and 5e-4 at n = 256 (12 tasks); at n = 1024, 5 of 5 tasks.
- At n = 64 and 256 the gap grows 4–5× over 10 steps, so the errors accumulate along the chain.
- Per query, the mean has moved significantly (|t| > 2.64) after ten steps on 66% of queries at
  n = 64, 46% at n = 256 and 27% at n = 1024 with AMP off (medians over tasks), against about 1%
  for the null. Averaged over queries the drift is about 0: each query's mean moves its own way, with
  no overall bias.
- The worst tasks have skewed or near-discrete targets: wine_quality, forest_fires and
  healthcare_insurance_expenses, with TV 0.13–0.15 at step 10 for n = 64 and 0.07–0.13 for n = 256.

## Run 2: does the gap matter for prediction?

**(a) Is the resampled average more accurate than F_n?** This compares the CRPS of F̄_j with the
CRPS of F_n on the true query targets. CRPS is convex in F, so averaging a finite number of chains
inflates the mixture's CRPS by about Var/M; that bias is removed. Median relative CRPS change,
where negative means the average is better:

| n | Step 1 | Step 10 | Tasks improved (step 10) | Wilcoxon p (step 10) |
|---|---|---|---|---|
| 64 | −0.2% | **−1.1%** | 13 of 14 | 0.003 |
| 256 | 0.0% | +0.2% | 5 of 12 | 0.08 |
| 1024 | about 0 | about 0 | 2 of 5 | 1 |

The null is about 0 throughout. At n = 64 the gain reaches −2.4%. Tasks with a larger gap tend to
gain more, but only weakly: the Spearman correlation between a task's TV and its CRPS change is −0.37.

**(b) Are the queries where the forecast drifts the badly predicted ones?** No. Within each context,
the Spearman correlation between a query's gap and its error is about ±0.05, the same as the null's.
The error was measured two ways: CRPS divided by the predictive sd, and |PIT − 0.5|. At n = 1024
the correlation with CRPS is negative (about −0.2).

## Check 4: the n = 1024 anomaly is mixed precision

`TabICLRegressor(use_amp="auto")` turns on automatic mixed precision (16-bit arithmetic) once the
context has at least 1,024 rows, or at least 60 features (`_sklearn/base.py`). Each refit then
carries independent rounding noise, so the average over chains is slightly wider than F_n. That
gap appears at step 1 and does not accumulate.

One-step TV on airfoil_self_noise, 2 contexts, 16 chains:

| n | AMP off | AMP on |
|---|---|---|
| 1024 | 0.002 | 0.011 (the default) |
| 256 | 0.004 (the default) | 0.007 |

Turning AMP off at n = 1024 removes about 80% of the gap, and forcing it on at n = 256 roughly
doubles it. The n = 1024 numbers in runs 1 and 2 are therefore mostly a precision artifact.

**Full rerun with AMP off at n = 1024** (5 tasks, 3 contexts each, 64 chains, `runs/martingale_ampoff/`):

- Median one-step TV is 0.0025, against 0.018 with AMP. Without the noise it grows about 5× over
  10 steps, to 0.0135, the same pattern as at n = 64 and 256.
- It still exceeds the null (0.0001–0.0003) on 5 of 5 tasks.
- The clean one-step gap shrinks steadily with context size: 0.017 at n = 64, 0.006 at n = 256,
  0.0025 at n = 1024.
- The worst tasks are again healthcare_insurance_expenses and wine_quality, with step-10 TV of 0.07
  and 0.06.
- The mixture's CRPS is unchanged (median change about 0), and the per-query gap still does not
  flag badly predicted queries. The
n = 64 and 256 results are unaffected: those contexts ran without AMP, since all included tasks
have fewer than 60 features. Any martingale-posterior use of TabICL at n ≥ 1024 should set
`use_amp=False`.

## Practical consequences

1. **Ordinary prediction is barely affected.** The gap costs at most about 1% CRPS, and only for
   contexts around 64 rows. Averaging over resampled contexts recovers that, at about 64× the
   compute.
2. **Chained uses are at risk.** The drift accumulates step by step. Martingale posteriors and
   autoregressive row generation therefore rest on a predictive that slowly wanders, and their
   uncertainty could be miscalibrated. This is untested. The test would be long chains, of
   hundreds of steps, on synthetic data with a known functional, checking credible-interval
   coverage.
3. **The gap is not an error detector.** Per query it does not point to where the model is wrong.
4. **Numerical precision matters for coherence.** AMP alone creates a gap comparable to the
   modelling gap at n = 256.

## Open

- Long-chain coverage test (consequence 2).
