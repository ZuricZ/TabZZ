# Wrap-up: the tilt line as one analysis paper (design, 2026-10-04)

Status: **proposed** (direction "A" chosen by the user on 2026-10-04, with E3 included).

## Goal

Close out D1 (regret-tilted post-training of TabICL-v2) as one analysis paper. The claim is that
regret-tilted post-training does not help a near-Bayes tabular foundation model, together with the
diagnosis of why. The target venue is TMLR or a negative-results track. The martingale-gap finding
is **not** part of this paper; it stays a separate short paper
(`docs/reports/2026-10-02-martingale-gap-report.md`).

**Success criteria:**
- The null is airtight: 5 seeds per arm, task-level paired stats, and the per-batch-SNIS artifact
  ruled out.
- There is a direct contrast with the closest prior work (RTFM).
- The paper is rewritten around the post-audit results, and every number traces to a run directory.

## Preservation (before anything is rewritten)

- **Paper:** copy the current draft to `paper/archive/2026-10-04-v1/`: the `.tex`, its compiled
  `.pdf` and `figs/`. Also tag the commit `paper-v1-pre-wrapup`. The rewrite then edits
  `paper/adversarial-post-training.tex` in place.
- **Markdown docs:** nothing under `docs/` is deleted or rewritten. Docs that become superseded get
  their status row in `docs/README.md` changed to *historical*, following the existing convention.
  New docs are added alongside them.

## Experiments

All runs post-train the released TabICL-v2 checkpoint. The evaluation is the existing one: the 17
BeyondArena IID tasks of at most 10k rows, task-level paired statistics, and released-model
reference G1 = 0.3470. Compute runs on the rented GPU, preferably an H100.

### E1: real corpus, 5 seeds

- **Arms:** the existing `g2_corpus_replay_lora` (uniform) and `g3_corpus_tilt_lora` (ESS 0.5). Seeds 3 and
  4 are added to the existing seeds 0–2; the configs are otherwise unchanged.
- **Report:** each arm vs G1, and tilt − uniform, with a 95% CI.
- **Why:** firms up the headline gain of uniform training (−0.49%, p = 0.022) and the tilt null
  (tilt worse than uniform, p = 0.035) beyond 3 seeds.

### E2: synthetic oracle tilt with the running normalizer, 5 seeds paired

- **Implement the decided normalizer** (`docs/design/2026-09-28-tilt-normalizer-decision.md`):
  - Weights w_i = e^{βg_i}/Ẑ, where Ẑ is a moving average of e^{βg} over the last K batches. The
    optimizer still steps every batch.
  - β is fixed, calibrated once so that ESS ≈ 0.5 on a pool of about 1k datasets.
  - Optional weight truncation, with the cap rate logged.
  - The Pareto-k̂ (PSIS) diagnostic is logged on a window of weights.
- **Arms:**
  - `s_synth_uniform_full`, extended to seeds 3–4.
  - New `s_synth_oracle_tilt_rn`: the oracle reward with the running normalizer, seeds 0–4. Each
    seed draws the same batch stream as its uniform seed.
- **Report:**
  - tilt − uniform.
  - Realized weight statistics: largest up-weight, ESS, k̂, and the cap rate if truncation is on.
  - Calibration (cov50/80/95).
- **Why:** the earlier null (+0.000014, p = 0.92) might be an artifact of per-batch SNIS (tail
  compression, β re-solved every step). With the fix, a null is attributable to the reward itself.

### E3: RTFM-style settings-level, unanchored tilt

- **Mechanism:** RTFM (arXiv 2512.03307), adapted to regression.
  - Exponential weights over **generator-setting cells**, with an entropy/ESS constraint. The
    weights are unanchored: π_k ∝ exp(βḡ_k) over the cells, not times the prior mass p0(k).
  - The reward is regret against the best of a set of GBDT baselines, per RTFM.
  - Built on the existing `FamilyMixturePrior` and `FamilyMixtureAdversary`. Each cell is a
    `TabICLPrior` restricted to one setting: prior type × binned `noise_std`/`init_std`, the two
    knobs that drive difficulty per the difficulty probe. 12 cells, not 2×3×3=18: TreeSCM ignores
    `init_std` entirely, so tree cells are split on `noise_std` alone (3 `tree_n{0..2}` cells);
    MLP cells keep the full noise × init split (9 `mlp_n{0..2}_i{0..2}` cells). 9 + 3 = 12
    (controller ruling 2026-10-04, after confirming the TreeSCM build path never reads
    `init_std`).
- **Arms:** `s_synth_rtfm_gbdt` (reward = regret vs best-of-GBDTs) and `s_synth_rtfm_oracle`
  (reward = oracle regret), 5 seeds each.
- **Control (added 2026-10-04):** `s_synth_cells_uniform` — same base distribution as the two
  RTFM arms (one cell drawn per batch, uniform over the 12 cells), no adversary, 5 seeds. The two
  RTFM arms are compared against this control, not against E2's `s_synth_uniform_full` (which
  samples datasets directly rather than drawing a cell first), since it is the one that holds the
  base distribution fixed. 5 more runs.
- **Report:**
  - Each arm vs the cells-uniform control.
  - Trajectories of π over the cells: where the mass goes, and whether it drifts towards
    degenerate cells.
  - Regret signal per cell.
  - `FamilyMixtureAdversary.step` logs `gbar_<cell>` (the EMA mean regret per cell) alongside
    `pi_<cell>` and `family_beta`; every arm also logs `grad_norm` and `w_max` (the largest
    realized weight, relative to uniform) every refresh step (controller ruling 2026-10-04).
- **Why:** it contrasts directly with the closest prior work, and the anchored (E2) vs unanchored
  (E3) comparison is one RTFM never ran. If GBDT regret has no signal on this model's prior, as
  the earlier Stage-1 and Stage-3 diagnostics suggest, the arm reports that as a finding.

### Already-done diagnostics (re-used, not re-run)

- GBDT regret is about 0 on about 80% of corpus batches (`docs/reports/2026-09-27-post-training-report.md`).
- Difficulty probe: ICC 0.96, HP R² 0.1–0.2.
- Learnability: hard instances stay hard at any n.
- Hardness: the gap tracks oracle R², and is large on near-noiseless but unlearnable functions.
- The scripts are in `experiments/paper1/*_probe.py`. Their figures are regenerated from the probes
  for the paper.

## Paper (rewrite of `paper/adversarial-post-training.tex`)

1. **Introduction:** tilting the prior towards hard data is the obvious lever for a foundation
   model trained on a prior. We show it fails for TabICL-v2 regression, and why. Positioning
   against APT, RTFM, PAIRED and Real-TabPFN.
2. **Method:** the existing theory (KL-DRO tilt, the KL-ownership framing, Danskin, the RLHF
   correspondence), compressed. Plus the running-normalizer estimator, and the anchored vs
   settings-level unanchored variants.
3. **Setup:** model, priors (the synthetic SCM prior and the leakage-audited real corpus), rewards
   (GBDT regret, oracle regret), evaluation protocol.
4. **Continued training helps a little:** E1 uniform, plus synthetic uniform.
5. **Tilts do not help:** E1 tilt, E2, E3, with weight diagnostics.
6. **Why:** the GBDT reference is beaten almost everywhere, and the oracle reference is
   unattainable (the difficulty, learnability and hardness probes).
7. **Lessons:** a tilt needs an attainable reference, and the instance (not the HPs) carries the
   difficulty. Future work: self-regret or learning progress, and instance replay.
8. **Limitations:** a single model; IID test tasks of at most 10k rows; small effect sizes.

Theory sections that the results no longer support (for example the anti-collapse claim) are
dropped or explicitly marked as unmeasured.

## Order of work

1. Preservation: the archive and the tag.
2. Running normalizer: TDD, with CPU-only tests.
3. Cell priors and RTFM config for E3: TDD, with CPU-only tests.
4. Config entries for E1, E2 and E3 (new seeds and new arms), plus a smoke run of each on the
   laptop with the tiny model.
5. Box runs: E1, E2 and E3 (about 35 training runs in total), queued and resumable.
6. Results: a report doc in `docs/reports/`, and figures.
7. Paper rewrite.

## Out of scope

- The martingale gap (separate paper).
- New reward designs (self-regret, learning progress).
- 10k-row contexts.
- Non-IID test slices.
- D2 as a standalone ablation.

## Risks

- **Box cost and preemption:** runs are resumable, and the queue skips finished seeds.
- **GBDT regret may be about 0 on the synthetic prior** (E3 then has nothing to tilt on). That is
  reported as the result, not engineered around.
- **Narrow novelty after RTFM:** the paper is framed as an analysis or negative result, with the
  anchored vs unanchored comparison and the diagnosis as its contributions.
