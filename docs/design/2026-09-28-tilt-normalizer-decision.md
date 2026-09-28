# Tilt normalizer: running Z instead of per-batch SNIS (decision, 2026-09-28)

Status: **decided, not implemented.** Applies to the next synthetic tilt run (10k-row contexts).

## Problem with the current per-batch SNIS

The target is the KL-DRO best response q(D) ∝ p(D)·exp(β g(D)), g = clamp(ℓ_θ − ℓ_orc, 0).
Today the weights are normalized inside each batch of B = 16 and β is re-solved every step
to hit ESS = B/2. Consequences:

- **Tail compression.** E[B·w̃ | D] ≈ B·e^{βg}/(e^{βg} + (B−1)Z) saturates at B: no dataset is
  up-weighted more than 16×, and one that q says deserves 16× gets ~8×.
- **No fixed target.** β depends on each batch's spread of g, so q changes every step; a
  batch of 16 easy datasets is reshaped as much as one that contains a genuinely hard one.
- **Batch-size bias.** Minibatch DRO gradients are biased by O(1/B) (Levy et al. 2020).
- With ESS 0.5 on 16 points the largest realized up-weight is ~3–4×: a mild local reshuffle.

So a tilt − uniform null from the 2026-09-28 short run rules out *within-batch reshuffling*,
not the tilt itself.

## Decision

1. **Running normalizer, step every batch.** w_i = e^{βg_i}/Ẑ, loss (1/B) Σ w_i ℓ_i, where Ẑ is
   a moving average of e^{βg} over the last K batches (bias O(1/(K·B)) plus lag). This is the
   moving-average estimator used for KL-regularized DRO (Qi et al., NeurIPS 2021 — verify the
   citation before relying on it).
2. **Fixed β**, calibrated once so ESS ≈ 0.5 on a ~1k-dataset calibration pool (optionally
   re-calibrated slowly). q is then a fixed, reportable object.
3. **Truncated IS** if weights are heavy-tailed (cap w at a multiple of its mean); log the cap rate.
4. **Pareto-k̂ (PSIS) diagnostic** on the weights over the window: k̂ < 0.7 means p covers the
   tilt; k̂ > 0.7 means β is too aggressive for the prior to reach.
5. At 10k rows, gradient accumulation over k micro-batches is used **for memory only**; the
   normalization is Ẑ, not the micro-batch sum.

## Rejected

- **Exact SNIS via accumulation over n batches** (divide summed Σ e^{βg}∇ℓ by S = Σ e^{βg}):
  exact, but n× fewer optimizer steps — past the critical batch size (McCandlish et al. 2018)
  that wastes the 600-step budget.
- **Sampling-importance-resampling (SIR) from a pool:** discards generated datasets and adds
  multinomial noise on top of the same information; weighted IS dominates it for a given pool.
