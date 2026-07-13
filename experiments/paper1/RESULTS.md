# Paper 1 — Experimental Results

Living record of the paper1 runs, with full configuration. All numbers are
reproducible from the named configs in `experiments/paper1/configs.py` via
`python -m experiments.paper1.run_experiment <config> --seed <s> --device cuda`.

---

## Stage 1 — Headline vs. Uniform Control (synthetic prior)

**Question.** Does the adversarial tilt (β=1, SNIS-reweighted rounds) beat a
compute-matched β=0 control on the synthetic prior? This is the decisive
ablation: same everything, only the tilt temperature differs.

### Configuration (identical across both arms unless noted)

| Component | Setting |
|---|---|
| **Model** | TabICL v2, regression, **monotone non-crossing CRPS head** (`num_quantiles=999`), `col_feature_group=False` |
| Backbone dims | `embed_dim=128`; col: 3 blocks / 4 heads / 128 inds; row: 3 blocks / 8 heads / 4 cls; **ICL: 12 blocks / 4 heads**; `ff_factor=2`, `norm_first=True` |
| **Adapter** | **LoRA** `rank=16`, `alpha=16` (scale=α/r=1.0), stages = `["icl", "head"]`; backbone frozen |
| **Prior** | `mix_scm` (tree + MLP SCM); `batch_size=16`, `batch_size_per_gp=4`; features ∈ [2, 20]; `max_seq_len=256`; train fraction ∈ [0.1, 0.9] |
| **Scheme** | `RoundBasedScheme` (frozen-regret post-training); **10 rounds × 100 steps/round**; `beta_mode="fixed"`; anchor γ=0.0 |
| **Tilt β** | **headline: β=1.0** · **uniform_control: β=0.0** (only difference) |
| **Reward** | GBDT **regret** = CRPS(model) − CRPS(reference), clamped ≥ 0, cached once/round |
| **Reference** | CatBoost **MultiQuantile** (49 anchor α), `iterations=200`, `thread_count=1`, per-dataset fits parallelized over cores; `min_train_rows=8` (else Gaussian floor) |
| **Loss (train)** | CRPS over 999 levels (Laio–Tamea pinball quadrature) |
| **Optimizer** | AdamW, `lr=1e-4`, grad-clip 1.0 |
| **Seeds** | 0, 1, 2 |
| **Compute** | Kaggle **Tesla T4** (16 GB); **~15.5 min/seed** (incl. ~47 s clone+install) |

### Results (final-round training metrics on the synthetic prior)

`loss` = mean SNIS-weighted CRPS over the round's 100 steps.
`regret` = mean excess `g_k = CRPS_model − CRPS_ref` over the cached batch.

| seed | headline loss | uniform loss | headline regret | uniform regret | regret Δ (H−U) |
|---|---|---|---|---|---|
| 0 | 0.5439 | 0.5475 | 0.0328 | 0.0289 | +0.0039 |
| 1 | 0.4793 | 0.4820 | 0.0462 | 0.0459 | +0.0003 |
| 2 | 0.5256 | 0.5240 | 0.0197 | 0.0208 | −0.0011 |
| **mean** | **0.5163** | **0.5178** | **0.0329** | **0.0319** | **+0.0010** |

Per-round ESS fraction stayed **0.97–0.99** in every headline round.

### Verdict — null (as expected on this distribution)

Headline ≈ uniform_control within seed noise: the loss gap (0.0015) and regret
gap (0.0010) are an order of magnitude below the seed-to-seed spread (~0.05 loss,
~0.02 regret), and the paired regret Δ flips sign across seeds.

**Mechanism.** ESS ≈ 0.98 ⇒ the SNIS weights are nearly uniform ⇒ β=1 and β=0
are almost the same computation. Regret is small (~0.03) and near-constant across
datasets, so the tilt has nothing to concentrate on.

**Root cause.** On the synthetic prior the model already matches the GBDT roughly
everywhere — there is **no tilted region**. The exploitable regret (and any tilt
gain) lives on real / OOD data, not the synthetic holdout. This is the expected
outcome of the synthetic control, not a failure of the method.

### Caveats

- These are **training metrics on the synthetic prior**, not a held-out benchmark.
  A real-data evaluation (TabArena regret panel) has **not** been run yet.
- Small scale relative to a production run (T4, LoRA r=16, 10 rounds).

---

## Stage 2 — Ablations

### `headline_rmse` — RMSE-regret variant (branch `rmse-regret`)

Cheap heuristic reward: model still trains on CRPS, but the tilt weights on the
**RMSE gap** to a single-output MSE GBDT (`loss_function="RMSE"`) instead of
CRPS vs MultiQuantile(49). Purpose: speed + benchmark-alignment + removing the
99-vs-999 quantile mismatch. Not strictly proper (heuristic).

Reference change only: CatBoost `loss_function="RMSE"` (single output) replaces
MultiQuantile(49); model side of the regret scored by RMSE on the mean-of-
quantiles point prediction. Everything else identical to `headline`.

- **Timing (seed 0, T4):** **6.8 min** (406 s run span) vs headline's **15.5 min**
  (929 s) → **2.3× faster**. So the MultiQuantile reference was ~half of
  headline's wall-time; collapsing it to a single MSE fit removes most of that.
- **Tilt signal:** RMSE regret has *more* spread than CRPS regret here —
  per-round `excess` reaches 0.155 (vs ≤0.046 for CRPS headline) and ESS dips to
  **0.93** (vs 0.97–0.99). Still near-uniform, so no strong tilted region on the
  synthetic prior, but the RMSE reward is marginally more discriminative.
- Final-round CRPS loss ≈ 0.549, comparable to headline (training loss is CRPS
  in both).

| round | 0 | 2 | 4 | 6 | 9 |
|---|---|---|---|---|---|
| loss | 0.596 | 0.560 | 0.495 | 0.515 | 0.549 |
| regret | 0.060 | 0.155 | 0.013 | 0.065 | 0.053 |
| ESS | 0.989 | 0.931 | 0.997 | 0.987 | 0.976 |

**Takeaway:** the RMSE-regret variant is a real ~2.3× speed win at r=16/full-model
on T4, with slightly stronger (but still weak) tilt signal on the synthetic prior.
The reference *was* a meaningful share of wall-time — worth keeping for larger
runs. Full 3-seed + real-data comparison still pending.

_Other ablations (oracle, progress, nll, saddle, LoRA-rank sweep, anchor,
learnable prior) — to be populated._

---

## Stage 3 — Real-data regret panels (does the tilted region exist?)

**Question.** The synthetic Stage-1 comparison was null because the synthetic
prior has no tilted region (regret near-constant, ESS≈0.98). Does a tilted region
exist on **real** data — i.e. datasets where the released TabICL v2 loses RMSE to
a gradient-boosted tree? These panels score the **released checkpoint** in-context
(fit context on train, predict test), reward = RMSE regret vs a CatBoost MSE
reference. Harness: `src/tabzz/eval/tabarena/`, leakage-guarded
(train∩val∩test=∅ asserted per split), per-set sizes reported.

### The three regimes

| regime | source | mean n_train | FM context | `tilted_frac` | `win_rate` |
|---|---|---|---|---|---|
| synthetic prior | TabICLPrior | 256 (seq) | full | **~0** | — |
| **small IID** (unstarved) | BeyondArena small-IID | 1,190 | full | **0.10** | **0.90** |
| **small non-IID** (unstarved) | BeyondArena non-IID ≤8k | ~965 | full | **0.25** | 0.75 |
| non-IID (mixed, capped) | BeyondArena non-IID all | 25,868 | capped 8,192 | **0.50** | 0.50 |
| large IID (starved) | OpenML suite 335 | 211,774 | capped 8,192 (~4%) | **0.56** | 0.44 |

*(suite 335 = Grinsztajn num+cat regression, official OpenML splits, 9 tasks/18
splits; BeyondArena IID = 17 small IID ≤10k, 10 tasks/20 splits; BeyondArena
non-IID = temporal (expanding time-ordered windows on `time_on`) + grouped
(GroupKFold on `group_on`), reconstructed **leak-safe** native splits, split-key
column dropped from features.)*

### Findings

1. **A real tilted region exists** — unlike the synthetic prior (~0), real data has
   a non-zero tilted fraction.
2. **Two independent axes inflate it, and they stack:**
   - **non-IID structure** — intrinsically harder even *unstarved*: 0.25 (non-IID)
     vs 0.10 (IID), ~2.5×.
   - **data starvation** — capping the FM's context while the GBDT trains on all
     rows: large IID jumps to 0.56, non-IID (mixed) to 0.50.
3. **On small IID, TabICL v2 is genuinely strong** (~90% win, intrinsic tilt ~10%).
   Its weakness concentrates exactly where BeyondArena says trees win — **non-IID
   and large/starved data** — and much of the *large* tilt is the starvation
   handicap, not intrinsic model quality.

### Caveats
- These score the **released checkpoint** — a baseline, *not* a test of adversarial
  post-training. The tilt-vs-uniform method comparison needs saved post-trained
  checkpoints (not yet wired).
- **Non-IID samples are tiny** (2–5 tasks; BeyondArena has few small non-IID
  *regression* datasets, and 2 large ones skipped on OOM). The **direction is
  robust** (consistent across four independent slices); the exact fractions are noisy.
- Reconstructed leak-safe splits (group-disjoint / time-ordered, asserted at
  generation) — not byte-identical to BeyondArena's official folds.
- suite 335 numbers use a capped FM context; the reconstructed BeyondArena IID
  splits are leak-safe but not leaderboard-identical.
