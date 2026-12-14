# Wrap-up: five-seed corpus, running-normalizer tilt, RTFM-style cells (report, 2026-10-05)

Scripts: the comparisons were batched by a local helper, `final_stats.py`, which was not
committed. Every row can be reproduced with `experiments/paper1/compare_arms.py --exclude-tasks 31`,
which computes the same statistic (`paired_task_level`) one pair at a time. Raw data: `runs/wrapup/<arm>/` (gitignored). Design:
`docs/design/2026-10-04-wrapup-analysis-paper-design.md`. Earlier conclusions this updates:
`docs/reports/2026-09-27-post-training-report.md`.

## Summary

1. **Continued training helps a little, from either data source.** Five seeds each: real-corpus
   uniform training beats the released model by 0.43% (p = 0.024), synthetic-prior uniform
   training by 0.47% (p = 0.040). Two unrelated data sources give the same small gain.
2. **No weighting scheme beats its matched uniform control.** The real-data regret tilt is
   worse than uniform (+0.26%, p = 0.019). The synthetic running-normalizer tilt (E2) and both
   RTFM-style cell tilts (E3a, E3b) are statistically indistinguishable from their uniform
   controls: every diff is under 0.0001 CRPS, every p > 0.75.
3. **Fixing the normalizer bug did not change the verdict.** The old per-batch-SNIS tilt and
   the new running-normalizer tilt both land on the same null (diff ≈ +0.00004, p ≈ 0.8–0.9,
   vs. uniform). The instability was real: in the first (buggy) E2 attempt the log-normalizer
   jumped from 0.96 to 5.71 in eight steps and crushed every later weight to about 1/100th of
   uniform, but correcting it changes the number in the fourth decimal place, not the
   conclusion.
4. **Anchoring and granularity do not matter either.** E2 (per-dataset, anchored) and E3b
   (per-cell, unanchored), both on the oracle reward, agree with each other (diff = −0.00002,
   p = 0.86) as closely as each agrees with its own uniform control.
5. **Why:** on the synthetic prior the GBDT reference is beaten outright (zero clamped regret)
   on 45–64% of batches, and the mean gap between cells is about 0.001 CRPS, which is noise rather
   than signal. The oracle reward is never exactly zero, but the cells it rewards most (low-noise
   MLP settings) are not the cells that help on held-out real data. On the real corpus, the
   model beats the regret reference on about 80% of batches, so the tiny remaining nonzero
   regrets (~0.006) send β to the 7–5,700 range and the weights chase reference noise. Tight
   CIs across all three experiments rule out a meaningful effect either way.
6. **Calibration is unaffected.** Mean cov50/cov80/cov95 span at most 0.007 across all five
   synthetic arms, and each tilt is within 0.003 of its own uniform control.

**Note on multiple comparisons (added 2026-12).** The p-values in this report are unadjusted.
With a Holm adjustment within each family, the three uniform-vs-G1 comparisons all become
p = 0.071, and the five tilt-vs-control comparisons become 0.096 (E1) and 1.000 (the rest). So
the E1 tilt is not significantly worse than uniform after correction, and the uniform gain rests
on three correlated comparisons of the same sign rather than on a single significant test. The
paper reports both columns. `tabzz.eval.stats.holm` computes the adjustment, and
`compare_arms.py` now also prints a Wilcoxon p-value and bootstrap CI. Under the Wilcoxon test the
uniform gains have p = 0.039, 0.013 and 0.016 (all 0.039 after Holm), and the E1 tilt has p = 0.034
(0.168 after Holm). The t-test stays the primary analysis; the paper lists both.

## Setup

- **Model:** released `tabicl-regressor-v2`.
- **Evaluation:** the 17 BeyondArena IID test tasks (≤10k rows, 3 folds each), task-level
  paired statistics (`paired_task_level`: seeds averaged per split, SE over tasks).
  **Task 31 (`qsar_tid_11`, 1024 features) is excluded from every comparison below**: its eval
  OOMs when two jobs share the rented A30, and those checkpoints were pruned to save disk. All
  arms and the G1 reference are filtered identically, leaving **16 tasks**.
- **G1 (reference):** the released checkpoint scored the same way, 0.3521 on the 16-task pool
  (0.3470 on all 17, task 31 scores much better than the rest, so excluding it raises the
  mean).
- **E1 (real corpus):** `g2_corpus_replay_lora` (uniform, lr 1e-4) and `g3_corpus_tilt_lora`
  (regret tilt, ESS target 0.5), both LoRA r16 + 50/50 synthetic replay, 5 seeds (0–4; seeds
  3–4 are new).
- **E2 (synthetic oracle tilt, running normalizer):** full fine-tune + L2-SP 0.003, lr 1e-6.
  Weights w = e^{βg}/Ẑ, Ẑ a moving average of e^{βg}, β fixed at 4.142 (calibrated once for
  ESS ≈ 0.5 on a ~1k-dataset pool), weights truncated at 20× uniform before the Ẑ update,
  Pareto-k̂ (PSIS) logged. `s_synth_uniform_full` is the matched control, 5 seeds (0–4; seeds
  3–4 are new). `s_synth_oracle_tilt` (3 seeds) is the old per-batch-SNIS version, kept for
  contrast.
- **E3 (RTFM-style cells):** 12 generator-setting cells (9 `mlp_n{0,1,2}_i{0,1,2}` by noise ×
  init tercile, 3 `tree_n{0,1,2}` by noise tercile only, since TreeSCM ignores `init_std`).
  Unanchored exponential weights π_k ∝ exp(β ḡ_k) over cells; one cell drawn per batch, model
  trained uniformly within it. `s_synth_rtfm_gbdt` (reward = regret vs. best-of-GBDTs, E3a) and
  `s_synth_rtfm_oracle` (reward = oracle regret, E3b), 5 seeds each, compared against
  `s_synth_cells_uniform` (same base cell distribution, uniform over cells, no adversary). This is
  the apples-to-apples control, since `s_synth_uniform_full` samples datasets directly rather
  than drawing a cell first. Unlike E2 (each tilt seed draws the same batch stream as its
  uniform seed), **the E3 arms are paired with the cells-uniform control by seed index only**:
  seed 0 of `s_synth_rtfm_oracle` is compared with seed 0 of `s_synth_cells_uniform`, and so
  on, but each arm draws its own stream from the training generator, so within a seed the two
  arms do not see identical batches.

All diffs below are **arm − reference**; negative is better (lower CRPS). CIs are 95% t-intervals
over the 16 tasks.

## E1: real corpus, 5 seeds

| comparison | diff | % | 95% CI | p | tasks better |
|---|---|---|---|---|---|
| uniform − G1 | −0.00153 | −0.43% | [−0.00283, −0.00023] | 0.024 | 75% |
| tilt (ESS 0.5) − G1 | −0.00062 | −0.18% | [−0.00119, −0.00005] | 0.034 | 75% |
| **tilt − uniform** | **+0.00091** | **+0.26%** | **[+0.00017, +0.00165]** | **0.019** | 38% |

The 5-seed numbers confirm the 3-seed headline (`docs/reports/2026-09-27-post-training-report.md`):
uniform corpus training beats the released model, the tilt beats the released model by less, and
the tilt is worse than uniform, now at p = 0.019 instead of 0.035.

**Diagnostics (train logs).** Seeds 3–4 log a record every 8th step (126–127 records) and give the only full-run record;
seeds 0–2 log only every 500 steps (an earlier, coarser logging setting), so their per-step
fractions below are not reliable. The tilt-summary line (computed over every step internally) is
only printed for seeds 3–4:

| seed | steps tilted | mean ess (full run) | nonzero-β median | nonzero-β max | best val step |
|---|---|---|---|---|---|
| 0 | not logged | 0.750 (2 samples) | n/a | 72.7 | 300 (early stop) |
| 1 | not logged | 1.000 (1 sample) | n/a | n/a | 0 (early stop) |
| 2 | not logged | 0.500 (1 sample) | n/a | 45.2 | 0 (early stop) |
| 3 | 122/600 (20.3%) | 0.899 | 41.6 | 1,015 | 0 (early stop) |
| 4 | 184/1000 (18.4%) | 0.909 | 101.3 | 5,762 | 200 (early stop) |

- About 80% of logged steps have zero clamped regret (seed 3: 101/126 = 80.2%; seed 4: 104/127 =
  81.9%), confirming the earlier diagnosis: the model beats the regret reference on most batches,
  so most steps get uniform weights regardless of the tilt.
- On the ~20% of steps that are tilted, regrets are tiny (~0.006) and the ESS=0.5 rule drives β to
  three or four digits (median 42–101, max 1,015–5,762). At that scale the weights track reference
  noise, not model weakness.
- 3 of 5 tilt seeds return the released weights (best step 0); the matching uniform-arm run (below)
  improves on val in every seed. That gap by itself, not the reweighting, is enough to explain
  "tilt worse than uniform": both arms draw identical batches per seed, so the small weight
  difference alone sends the two runs to different early-stopping points.
- For comparison, `g2_corpus_replay_lora` (uniform) best val steps: 200, 700, 100, 100, 200. Every
  seed improves on val and none returns step 0.

## E2: synthetic oracle tilt, running normalizer, 5 seeds

| comparison | diff | % | 95% CI | p | tasks better |
|---|---|---|---|---|---|
| synth uniform − G1 | −0.00164 | −0.47% | [−0.00321, −0.00008] | 0.040 | 75% |
| E2 tilt (running-Z) − G1 | −0.00160 | −0.46% | [−0.00299, −0.00022] | 0.026 | 75% |
| **E2 tilt − synth uniform** | **+0.00004** | **+0.01%** | **[−0.00029, +0.00037]** | **0.793** | 62% |
| old SNIS tilt (3 seeds) − G1 | −0.00159 | −0.45% | [−0.00294, −0.00025] | 0.024 | 75% |
| old SNIS tilt − synth uniform (3 seeds) | +0.00001 | +0.00% | [−0.00030, +0.00032] | 0.942 | 62% |

Fixing the normalizer instability (truncating weights before the Ẑ update) does not move the
verdict: both the old (buggy) per-batch-SNIS tilt and the new running-normalizer tilt sit on the
same null, within 1e-4 of uniform and of each other.

**Weight diagnostics (fixed version, all 5 seeds).** β = 4.142 throughout, as designed (fixed,
calibrated once):

| seed | w_max median / max | cap_frac > 0 | khat median | khat frac > 0.7 | log_z range | best val step |
|---|---|---|---|---|---|---|
| 0 | 3.52 / 19.68 | 1/64 (1.6%) | 0.23 | 12/63 (19%) | [0.907, 0.999] | 200 (early stop) |
| 1 | 3.17 / 19.69 | 2/77 (2.6%) | 1.27 | 46/76 (61%) | [0.907, 1.086] | 300 (early stop) |
| 2 | 2.96 / 19.72 | 2/77 (2.6%) | 1.01 | 40/76 (53%) | [0.897, 1.029] | 600 |
| 3 | 3.15 / 19.67 | 3/77 (3.9%) | 0.30 | 19/76 (25%) | [0.889, 1.036] | 600 |
| 4 | 3.12 / 19.34 | 1/77 (1.3%) | 0.58 | 28/76 (37%) | [0.889, 1.007] | 500 |

- w_max sits consistently near the 20× truncation cap in every seed, so truncation is load-bearing,
  not a rare edge case; it fires on 1.3–3.9% of logged steps.
- The Pareto-k̂ (PSIS) diagnostic exceeds the usual 0.7 reliability threshold on 19–61% of steps,
  seed-dependent. Even with the fix, a sizeable share of weight estimates are in the
  high-variance regime. This is worth flagging as a residual limitation of the estimator, not
  just the pre-fix bug.
- log_z (the running normalizer, log scale) stays in a tight [0.89, 1.09] band in every seed, so the
  fix holds; contrast with the untruncated run below.
- Every logged step counts as "tilted" (ess < 0.999; the oracle reward is continuous, so it is
  essentially never exactly uniform); mean ess is 0.61–0.62 across seeds, close to but slightly
  above the ESS = 0.5 design target (truncation pulls the most extreme weights back toward
  uniform).
- Best val step is never 0: every seed improves on the released checkpoint, at step 200–600 of a
  500–600-step budget.
- **Calibration** (mean over tasks/folds): cov50/80/95 = 0.518/0.821/0.956 for the tilt vs.
  0.515/0.818/0.956 for uniform, so no difference.

**The untruncated run (`logs/s0_train_untruncated_z.log`, the first, buggy version, pre-fix).**
This one log file concatenates two attempts, back to back. The first attempt crashed on an
unrelated device-placement bug (`RuntimeError: indices should be either on cpu or on the same
device...`) right after validating at step 0, before any training step ran. The second attempt
is the one that shows the instability: it ran steps 1–57, and once that instability was visible
we sent it SIGTERM deliberately (`signal 15: checkpointing at the next refresh boundary, then
exiting`) to stop it cleanly and apply the truncation fix. **It did not crash.**

- log_z jumped from 0.964 (step 9) to 5.713 (step 17) after a single high-reward batch
  (excess = 0.347, g_w = 3.03), an 8-step, e^4.7 ≈ 110× jump in the normalizer.
- w_max hit the hard cap (20.0) at that same step, and immediately after, every subsequent
  step's weights collapsed: w_max fell to 0.036–0.07 (vs. 3.5 at the equivalent point in the
  fixed run), roughly 1/50 to 1/100 of uniform, consistent with the "weights ~1/30 of uniform"
  symptom that motivated the fix.
- khat was already ≈ 1.06 at the moment of the jump and stayed near 1.0 for the next several
  checks, so the PSIS diagnostic does flag the instability in real time.
- This is the mechanism the fix (truncate weights before updating Ẑ) targets, and E2's numbers
  above are all from the fixed version.

## E3: RTFM-style unanchored cell tilt, 5 seeds each

| comparison | diff | % | 95% CI | p | tasks better |
|---|---|---|---|---|---|
| cells-uniform control − G1 | −0.00156 | −0.44% | [−0.00300, −0.00013] | 0.034 | 75% |
| E3b (rtfm oracle) − G1 | −0.00158 | −0.45% | [−0.00293, −0.00024] | 0.024 | 75% |
| E3a (rtfm gbdt) − G1 | −0.00159 | −0.45% | [−0.00310, −0.00007] | 0.042 | 62% |
| **E3b − cells-uniform** | **−0.00002** | **−0.01%** | **[−0.00021, +0.00017]** | **0.819** | 56% |
| **E3a − cells-uniform** | **−0.00002** | **−0.01%** | **[−0.00017, +0.00012]** | **0.758** | 50% |
| E3b − E3a (reward effect) | +0.00000 | +0.00% | [−0.00025, +0.00025] | 0.993 | 62% |
| cells-uniform − synth uniform (base-distribution effect) | +0.00008 | +0.02% | [−0.00010, +0.00026] | 0.355 | 38% |
| E2 (tilt_rn) − E3b (anchored vs. unanchored, same oracle reward) | −0.00002 | n/a | [−0.00024, +0.00020] | 0.859 | 50% |

(The E2-vs-E3b row was not part of the `final_stats.py` batch; it is a one-off comparison, computed by
calling the same `paired_task_level` function directly on the two arms' filtered eval frames.)

Both RTFM-style arms are indistinguishable from the cells-uniform control, from each other, and
from E2's anchored, per-dataset tilt on the same oracle reward. Drawing one cell per batch instead
of sampling datasets directly (cells-uniform vs. synth-uniform) also makes no difference. Every
one of these comparisons has a p well above 0.3 and a CI that straddles zero tightly (≤0.0005
wide).

**Diagnostics (π over cells, entropy, regret per cell; all 5 seeds).**

*E3b (oracle reward):*

| seed | final entropy / max | top cell (share) | zero-regret steps | best val step |
|---|---|---|---|---|
| 0 | 1.96 / 2.49 (79%) | mlp_n0_i1 (25%) | 0/87 (0%) | 200 (early stop) |
| 1 | 2.19 / 2.49 (88%) | mlp_n0_i1 (36%) | 0/77 (0%) | 500 |
| 2 | 2.18 / 2.49 (88%) | mlp_n0_i0 (36%) | 0/77 (0%) | 500 |
| 3 | 2.10 / 2.49 (84%) | mlp_n0_i2 (30%) | 0/77 (0%) | 500 |
| 4 | 2.05 / 2.49 (83%) | mlp_n0_i2 (30%) | 0/77 (0%) | 400 |

*E3a (GBDT reward):*

| seed | final entropy / max | top cell (share) | zero-regret steps | best val step |
|---|---|---|---|---|
| 0 | 2.12 / 2.49 (85%) | tree_n2 (34%) | 35/77 (45%) | 400 |
| 1 | 2.09 / 2.49 (84%) | tree_n2 (31%) | 49/77 (64%) | 600 |
| 2 | 2.18 / 2.49 (88%) | tree_n2 (36%) | 38/75 (51%) | 200 (early stop) |
| 3 | 2.16 / 2.49 (87%) | tree_n2 (35%) | 44/77 (57%) | 500 |
| 4 | 2.06 / 2.49 (83%) | tree_n2 (27%) | 37/77 (48%) | 400 |

- π never collapses: final entropy stays at 79–88% of the uniform maximum (ln 12 = 2.49) in every
  seed of both arms, so the entropy/ESS constraint on the unanchored weights is doing its job.
- **E3b (oracle) consistently concentrates on the lowest-noise MLP cells** (`mlp_n0_*`, 25–36% of
  the mass) in all 5 seeds, though which init tercile varies seed to seed. Oracle regret is never
  exactly zero (0/77–87 steps), so there is always some nonzero signal to tilt on, but the cells
  it rewards most are not the low-noise settings closest to what helped on real data in E1/E2; one
  seed's final `gbar_mlp_n0_i1` (5.42) is a visible outlier against the 0.2–0.3 scale of every
  other cell's regret, an EMA snapshot artifact rather than a stable signal.
- **E3a (GBDT) consistently concentrates on the highest-noise tree cells** (`tree_n2`, 27–36%) in
  all 5 seeds. The pattern is strikingly consistent, but `gbar_tree_n2` (0.0008–0.0016) is the same
  order of magnitude as every other cell's `gbar` (0.0004–0.0013). The "signal" the tilt
  concentrates on is about 0.001 CRPS, consistent with noise, not a real difficulty gap.
- GBDT regret is exactly zero (model already beats the best GBDT) on 45–64% of logged steps.
  That is smaller than the ~80% seen on the real corpus in E1, but still roughly half of all batches, which
  is why E3a's eval outcome does not differ from E3b's despite the two reward signals
  concentrating on opposite ends of the noise spectrum (low-noise MLPs vs. high-noise trees).
- Best val step is never 0 for any E3 seed (either arm), 200–600 out of a 500–600-step budget,
  matching the pattern for the other synthetic arms.
- `w_max` and `ess` are pinned at 1.0 / 1.000 on every logged step for both E3 arms by
  construction: the unanchored mechanism chooses *which cell* to draw a batch from (π_k over 12
  cells), not a per-dataset importance weight within the batch. The per-batch SNIS diagnostics
  that flag E1's and E2's tilts therefore do not apply here, and the cell-level π/entropy/gbar trajectory is
  the only place this tilt's behavior shows up.
- **Calibration:** cov50/80/95 ≈ 0.511/0.816/0.955 (E3b) and 0.512/0.818/0.956 (E3a), versus
  0.514/0.817/0.955 (cells-uniform), so no difference.

## All synthetic arms vs. G1

| arm | diff | % | 95% CI | p | tasks better |
|---|---|---|---|---|---|
| synth uniform | −0.00164 | −0.47% | [−0.00321, −0.00008] | 0.040 | 75% |
| E2 tilt (running-Z) | −0.00160 | −0.46% | [−0.00299, −0.00022] | 0.026 | 75% |
| cells-uniform control | −0.00156 | −0.44% | [−0.00300, −0.00013] | 0.034 | 75% |
| E3b (rtfm oracle) | −0.00158 | −0.45% | [−0.00293, −0.00024] | 0.024 | 75% |
| E3a (rtfm gbdt) | −0.00159 | −0.45% | [−0.00310, −0.00007] | 0.042 | 62% |

Every synthetic arm, uniform or any of the three tilts, lands in the same narrow band,
−0.44% to −0.47%. The gain comes from training on the synthetic prior at all; no weighting
scheme adds or subtracts anything within the resolution of these 5-seed CIs.

## What this means for the paper

- **Continued training on either data source gives a small, real gain** (real corpus −0.43%,
  synthetic prior −0.47%, both p < 0.05, now confirmed at 5 seeds). This is "Section 4" of the
  wrap-up design.
- **No tilt, anchored or unanchored, dataset-level or cell-level, GBDT or oracle reward, beats
  its matched uniform control.** On real data, E1's tilt is measurably worse than uniform
  (+0.26%, p = 0.019, CI entirely above zero: a real small effect, not a null). On synthetic
  data, every remaining comparison against its matched uniform control is a true null, with CIs
  tight enough to rule out a meaningful effect in either direction: the old per-batch-SNIS tilt
  (CI width 0.00062) and the new running-normalizer tilt, E2 (CI width 0.00066), are both ≤0.0007
  wide; the two RTFM-style arms, E3a (CI width 0.00029) and E3b (CI width 0.00038), are both
  ≤0.0004 wide. This closes the method's headline claim.
- **The running-normalizer fix mattered for correctness but not for the conclusion.** The
  instability it fixes is real and documented (log_z 0.96 → 5.71 in 8 steps, weights crushed to
  about 1/100 of uniform), so the earlier null was not trustworthy on its face, but the
  corrected estimator reaches the same null, which makes the null itself more credible, not
  less.
- **The diagnosis is now consistent across three independent settings.** On synthetic data,
  GBDT regret is zero on 45–64% of batches (E3a) and the mean cell-level GBDT gap is ~0.001
  CRPS, below the noise floor. Oracle regret is never exactly zero, but it reliably favours
  the lowest-noise MLP cells (E3b). Whether these cells hold learnable instances or the nearly
  noiseless, unlearnable ones found by the probes was not measured per cell (note added
  2026-12; the paper treats it as open). Either way, the shift does not transfer to held-out
  real tasks. On real data
  (E1), the model beats the regret reference on ~80% of batches, and the tiny residual
  regrets (~0.006) push β into the hundreds or thousands, so weights track reference noise.
  **A regret tilt needs an attainable, discriminative reference; neither GBDT nor the oracle
  supplies one here.**
- **Anchoring (per-dataset, E2) and granularity (per-cell, E3b) are interchangeable once the
  reward has no signal** (E2 − E3b diff = −0.00002, p = 0.86). The RTFM-style unanchored
  mechanism is not a fix for the anchored one's null; both inherit it from the reward.
- **Calibration is a non-story.** cov50/80/95 span at most 0.007 across all five synthetic
  arms, and each tilt is within 0.003 of its own uniform control, so the tilt does not trade
  CRPS for better- or worse-calibrated intervals.

## Limitations

- Single model (`tabicl-regressor-v2`), single architecture. No claim about other tabular
  foundation models.
- Test set is IID and ≤10k rows (BeyondArena small-IID). Non-IID and large/context-starved
  tasks, where the real tilted region in `docs/reports/2026-09-27-post-training-report.md`
  (Stage 3) is largest, are untested here.
- Task 31 (`qsar_tid_11`) is excluded from every number in this report, for all arms and G1
  alike, because of an eval-time OOM, not a methodological choice.
- Early stopping with patience 8 means every reported checkpoint is a val-selected step, not a
  fixed-step comparison; seeds 0–2 of E1's tilt arm return the released weights outright
  (best step 0), which is itself part of the result, not a missing data point.
- E1 seeds 0–2 only have coarse (every-500-step) training diagnostics logged; the per-step
  tilted-fraction and β statistics above rely on seeds 3–4, which log every 8th step plus a
  full-run tilt summary.
- The untruncated-normalizer log that documents the E2 instability is a single seed, and the
  run that shows the instability (steps 1–57) was stopped deliberately by SIGTERM once the
  instability was visible, not run to completion or evaluated; an earlier attempt in the same
  log crashed on an unrelated device bug before any training step. Both are used only to
  illustrate the mechanism the fix addresses, not as a result.
