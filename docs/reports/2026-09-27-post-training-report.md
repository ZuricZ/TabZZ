# Adversarial post-training of TabICL-v2: what we found (report, 2026-09-27)

This report sums up the D1 line of work to date. It covers what we set out to test, what was
broken, what we measured once it was fixed, and what we conclude. The raw numbers and exact
configurations are in [`experiments/paper1/RESULTS.md`](../../experiments/paper1/RESULTS.md).
The audit and bug list are in
[`design/2026-09-24-d1-audit-and-reset-design.md`](../design/2026-09-24-d1-audit-and-reset-design.md).

## TL;DR

1. **Every D1 result before 2026-09-24 is invalid.** The audit found bugs that made the tilt a
   no-op (β fixed at 1 on regrets of ~0.03) and made post-training memorize a few cached
   batches. So none of the earlier runs tested the method.
2. **Continued pretraining of the released TabICL-v2 on a screened real corpus helps a little.**
   The corpus has 105 leakage-audited OpenML regression datasets. On all 17 BeyondArena
   small-IID datasets, test CRPS drops by 0.49% (3 seeds, p=0.022). Two different recipes, replay
   + LoRA and full fine-tuning with L2-SP, give about the same gain.
3. **The regret tilt, the paper's core mechanism, does not help in this setting.** We tilted the
   corpus datasets by exp(β·regret against CatBoost) at three strengths (ESS 0.5, 0.8, 0.9).
   Each gave about −0.0005 vs the released model, against −0.0017 for uniform training. None
   beat uniform.
4. **We consider the real-data SFT tilt story dead as a headline.** The next direction is
   post-training with the tilt on the *synthetic* prior, with a reward that has signal there (see
   "Next").

## Setup (valid runs only, branch `fix/d1-audit`)

- **Model.** Released `tabicl-regressor-v2`, with a CRPS loss over 999 quantiles.
- **Splits.** These are disjoint by construction and checked by the overlap guard (target
  fingerprint, normalized name, column-name Jaccard):
  - **Train:** first the 10 OpenML-335 "dev" tasks; later a 105-dataset OpenML corpus
    (>= 1024 rows, >= 20 distinct targets, deduplicated, 18 renamed copies of test sets
    removed).
  - **Val:** the 7 OpenML-335 held-out tasks, used for early stopping and model selection only.
  - **Test:** all 17 BeyondArena small-IID datasets, 3 folds each. It is scored once per
    checkpoint and never used for selection.
- **Statistics.** Paired and task-level (`paired_task_level`): seeds are averaged per split, and
  the SE is over tasks.
- **Training.** Fresh batches every step; validation every 100 steps; early stopping (patience
  8 in Plan B); the best checkpoint is kept, with step 0 (the released model) included.
- **Hardware.** One rented A30 (24 GB). About 3 s per step for tilt runs and about 45–75 min per
  seed.

## Findings, in order

### 1. The pipeline is sound (gate G1)

At lr 0, the checkpoint → eval path reproduces the released model: 0.2561 vs 0.2562 on the
original 7-dataset test set, and 0.3470 on the 17-dataset one.

### 2. Real data from a small pool hurts (gate G2)

Plain continued training on the 10 dev tasks makes test CRPS worse, and more so at higher lr
(+0.0072 at 3e-6, p=0.03). With validation on, val loss rises from the very first check at every
lr, while train loss keeps falling. The model specializes to the 10 datasets. Longer contexts
(1024 rows) do not fix it.

### 3. Synthetic replay + LoRA makes it safe, not useful

Drawing half the batches from the synthetic pretraining prior and training only LoRA adapters
cuts the val damage from +12.8% to +0.3%, but it never beats the released model.

### 4. More real data is the lever (Plan B)

With the 105-dataset corpus in place of 10 tasks, uniform continued pretraining beats the
released model:

| arm | diff vs released | 95% CI | p | tasks better |
|---|---|---|---|---|
| replay 50/50 + LoRA r16, lr 1e-4, 3 seeds | **−0.00170 (−0.49%)** | [−0.0031, −0.0003] | 0.022 | 76% |
| full FT + L2-SP 0.003, lr 3e-7 (val-selected), 1 seed | −0.00119 | | 0.04 | 71% |

This is the one positive result so far. The gain is small, and it rests on 3 seeds (see
caveats).

### 5. The regret tilt does not help

This arm is identical to the uniform replay + LoRA arm except for the dataset weights, which
are ∝ exp(β·regret). Regret is CRPS minus the CRPS of a CatBoost RMSEWithUncertainty reference,
clamped at 0 and cross-fitted, with β set so the ESS hits the target. A test enforces that the
weights are the only difference.

| arm (3 seeds) | diff vs released | p | steps actually tilted |
|---|---|---|---|
| uniform | −0.00170 | 0.022 | n/a |
| tilt, ESS 0.5 | −0.00046 | 0.010 |, (not logged) |
| tilt, ESS 0.8 | −0.00044 | 0.052 | 19–22% |
| tilt, ESS 0.9 | −0.00044 | 0.045 | 19–22% (mean ESS 0.98) |

Tilt − uniform at ESS 0.5 was +0.0012 (tilt worse, p=0.035). At all three strengths, seeds 1 and
2 returned the released weights, because val never improved; only seed 0 improved on val.

**Why the tilt has nothing to work with:**
- **The model beats the reference almost everywhere.** About 80% of steps have zero clamped
  regret on every dataset in the batch, so their weights are uniform. On the synthetic replay
  batches, regret is always zero.
- **Regrets are tiny (~0.006).** The ESS rule then drives β to ~70, so the weights follow noise
  in the reference.
- **The data-hungry regime is the wrong place to reweight.** What helped in finding 4 was *more*
  data, and a tilt effectively trains on fewer datasets per step.

**The tilt − uniform gap is probably trajectory noise, not the weighting.** Even at ESS 0.9
(nearly uniform), the tilt seeds behave unlike the uniform seeds. Code reading shows both arms
draw identical batches for a given seed (neither the reward nor the adversary consumes the
shared generator). So the small weight differences alone send the runs down different
trajectories, and with val differences of ~1e-4, early stopping picks different checkpoints.
That would turn "the tilt is worse" into "the tilt has no effect". It would not turn it into
a gain.

## Conceptual lessons

- **On its own pretraining prior, the released model is close to Bayes-optimal.** It beats
  CatBoost on essentially every synthetic dataset, so GBDT regret is ~0 there, and a
  GBDT-regret tilt on synthetic data has no signal.
- **On real data, the region where the model loses to trees exists but is small for small-IID
  data (~10% of datasets).** It is larger for non-IID and for large datasets whose context
  gets truncated. Our test set is small-IID, where there is least to gain.
- **The reward must separate "the model is wrong" from "the data is noisy".** Clamped regret
  against an imperfect reference mixes the two, and a strong tilt amplifies the reference's
  noise.
- **Evaluation power matters as much as the method.** Val differences are ~1e-4, and 3 seeds
  cannot tell a 0.001 effect from data-order noise. Any headline claim needs more seeds.

## Engineering that stays useful

- Unified `TrainingScheme` with Reward/Adversary strategies, cross-fitting, and an ESS-controlled
  β.
- Resumable, preemption-safe training: atomic checkpoints, SIGTERM handling, a resumable sweep
  driver (`experiments/paper1/g2_sweep.py`).
- Validation, early stopping, and restoring the best checkpoint (`training/runner.py`).
- Fast real-data prior: only the drawn rows are preprocessed, with worker processes; about 10×
  faster.
- A screened, leakage-audited real corpus, and an overlap guard with column-name Jaccard. That
  guard caught 18 renamed copies of test sets that the target-fingerprint check had missed.
- Chunked prediction in eval, which is exact and fixes the out-of-memory error on 1024-feature
  datasets.
- A cloud setup script, a prefetch script, and queue scripts (`scripts/cloud/`).

## Open caveats

- The positive corpus result rests on 3 seeds, and runs are sensitive to small trajectory
  differences. It should be re-confirmed with 5 seeds before it is claimed.
- Test covers only small-IID data. Non-IID and large datasets, where trees win more often, are
  not tested.
- Anti-collapse, a claim in the paper, has been argued but never measured.

## Next

1. **Post-training tilt on the synthetic prior.** The design is in progress. Start from the
   released checkpoint and train only on synthetic data. Use per-dataset SNIS weights, and a
   reward the synthetic prior can support: the model's excess loss over the known noise floor.
   The generator knows the true noise; the privileged-label code is on `decoupled-icl`. A
   uniform synthetic arm is the control, and the test remains BeyondArena. A second reward,
   miscalibration of the predicted quantiles (PIT error), ties in the uncertainty angle.
   - **Known risk:** because the model is near-Bayes on this prior, the tilt mostly shifts
     the effective prior. Whether that transfers to real data is an empirical question.
   - Code for (1) is in (plan 2026-09-27-synthetic-oracle-tilt-plan); box stages: probe → lr → main.
2. **Optional:** a 5-seed confirmation of the uniform corpus gain.
