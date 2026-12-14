# Paper 1: Experimental Results

**How to read this log.** Entries are not in date order. The valid, post-audit record is:
the Phase-1 gates and Plan B (next section, 2026-09-25 to 09-27), the wrap-up (E1, E2, E3,
2026-10-05) and the oracle-gap probes (both at the end). The Stage-3 real-data regret panels
score the released checkpoint only and are unaffected by the audit. Everything else under
the "Pre-audit runs" heading is kept as a historical record.

> **⚠ 2026-09-24 audit: the pre-audit method results are invalidated.** None of them tested
> the method. See `docs/design/2026-09-24-d1-audit-and-reset-design.md` §2.
>
> | Result | Why it is invalid |
> |---|---|
> | Stage-1 headline vs uniform | β=1 on g≈0.03 is a no-op tilt (F4); the loss column is on memorized batches (F1) |
> | TabPFN-regret tilt, random base | Random base, plus F1, F2 and F4 |
> | TabPFN-regret tilt, released base (+0.027; 0.256→0.43) | The degradation is the recipe (F1 batch reuse ×100, F2 non-LoRA weights trainable); the tilt effect is 1.4σ at task level |
> | φ-reshaping on/off (0.469 vs 0.489) | φ₀ bug (F5), no HP diversity (F6), barely-trained models; about 1σ at task level |
>
> Re-run on branch `fix/d1-audit` after the Phase-1 gates G1 and G2 pass.

---

## Phase-1 gates G1 / G2 (2026-09-25, branch `fix/d1-audit`): valid

**Splits.** Train: OpenML suite 335 "dev" partition (10 tasks). Val: suite 335 "held_out"
partition (7 tasks, never trained on). Test: BeyondArena IID held-out pool (7 tasks, 3 folds →
21 splits). The F19 overlap guard confirms that neither OpenML pool shares data with the test set.
Settings are chosen on **val** only. Test CRPS is a paired task-level comparison against G1
(`paired_task_level`, SE over tasks); "pass" means diff ≤ 1 SE.

**Hardware.** A30 24 GB, 16 vCPU; torch 2.10 cu128. Reproduce with
`python -m experiments.paper1.g2_sweep` (commits up to `2c09d02`).

### G1: lr=0 reproduces the released model: **PASS**

`g1_released_lr0` (20 steps at lr 0) → test CRPS **0.2561** vs released 0.2562 ± 0.001, both
locally (3050 Ti) and on the A30. The checkpoint → eval path is sound.

### G2: uniform continued training on real data: **no setting improves the model**

Full fine-tune (all 29.4M params), AdamW, cosine schedule with warmup 100, peak lr as listed,
2000 steps, 16 datasets × 256 rows per batch, fresh batches every step (F1).

| peak lr | L2SP γ | test CRPS | diff vs G1 | SE (task) | p | tasks better | gate |
|---|---|---|---|---|---|---|---|
| 3e-7 | 0 | 0.2555 | −0.0006 | 0.0017 | 0.75 | 2/7 | pass |
| 3e-7 | 0.003 | 0.2555 | −0.0006 | 0.0017 | 0.73 | – | pass |
| 1e-6 | 0 | 0.2582 | +0.0021 | 0.0020 | 0.33 | 3/7 | fail (by 1e-4) |
| 3e-6 | 0 | 0.2633 | **+0.0072** | 0.0027 | **0.03** | 1/7 | fail |

The harm grows with lr. At 3e-7 the weights barely move: the L2SP penalty is ~1e-8, and γ=0.003
matches γ=0. The γ=0.003 cells at 1e-6 / 3e-6 were stopped as uninformative.

**`g2_long`** used 4 datasets × 1024 rows per batch (matching the eval's long contexts), with val
at 1024 rows every 100 steps, early stopping (patience 5), and the best checkpoint kept (step 0
included):

| peak lr | val@0 | val@100 | val@200 | val@300 | val@400 | val@500 | outcome |
|---|---|---|---|---|---|---|---|
| 1e-5 | **0.1213** | 0.1224 | 0.1231 | 0.1247 | 0.1249 | 0.1246 | early stop → step 0 |
| 3e-5 | **0.1213** | 0.1245 | 0.1258 | 0.1268 | 0.1280 | 0.1281 | early stop → step 0 |
| 1e-4 | **0.1213** | 0.1293 | 0.1321 | 0.1347 | 0.1355 | 0.1368 | early stop → step 0 |

Training loss falls throughout (lr 1e-5: 0.32 → 0.25 over the same steps), while val on unseen
tasks rises from the first check at every lr. Test CRPS of the returned checkpoint equals G1
exactly (diff 0.0000), which validates the best-checkpoint path end to end.

### Verdict

Continued training of the released TabICL-v2 on this pool **specializes it to the 10 training
datasets at the expense of unseen ones**. The damage is monotone in lr. Longer (1024-row)
contexts do not fix it, so a context-length mismatch is not the cause. The G2 recipe as specified
(spec §3) therefore does not give the adversarial arms a non-destructive base to build on.
Reweighting a pool whose uniform training only hurts cannot help.

### G2-replay: synthetic replay + LoRA: non-destructive, but still no gain (2026-09-26)

`g2_replay_lora` draws each batch whole from the real pool or the synthetic TabICL prior, 50/50
(`ReplayPrior`), and trains LoRA r16 only (843k of 29.4M params). Everything else matches
`g2_long` (1024 rows, val every 100 steps, patience 5). A fresh box reproduced G1 at 0.2561, and
the overlap guard confirmed all 17 OpenML train+val datasets are disjoint from test.

| peak lr | val@0 | @100 | @200 | @300 | @400 | @500 | outcome |
|---|---|---|---|---|---|---|---|
| 1e-4 | **0.12132** | 0.12142 | 0.12140 | 0.12164 | 0.12163 | 0.12168 | early stop → step 0 |
| 3e-4 | **0.12132** | 0.12151 | 0.12164 | 0.12211 | 0.12195 | 0.12178 | early stop → step 0 |

At step 500 and lr 1e-4, val is +0.3% here against +12.8% for full fine-tuning on real data
alone, so replay + LoRA removes ~97% of the damage. It still never goes below the released
model's val loss. **Replay makes post-training safe, not useful.** The remaining post-training
lever is data: the 10-task pool may simply hold nothing the model does not already know. Plan B
trains on the verified 279-dataset OpenML corpus (`experiments/corpus/regression_corpus.csv`).

### Plan B: corpus post-training WORKS; the regret tilt does not help (2026-09-26/27)

**Setup.**
- Training data: 105 real OpenML regression datasets (`experiments/corpus/train_corpus.csv`). They
  are screened (>= 1024 rows, >= 20 distinct targets, parseable, not near-deterministic, deduped)
  and leakage-audited against all 44 BeyondArena datasets by name, target fingerprint and
  column-name Jaccard, which dropped 18 renamed copies.
- Val: the 7 OpenML-335 held-out tasks, as before (val@0 = 0.12132).
- **Test: all 17 BeyondArena <= 10k-row IID datasets** (`--pool all`; `mercedes_benz` is
  excluded as a val task). G1 = **0.3470** (the chunked eval scores all 17, including
  `qsar_tid_11`).
- The overlap guard confirmed all 122 OpenML train+val datasets are disjoint from the 17 test
  datasets.

**Uniform continued pretraining beats the released model** (test diffs vs G1, paired, SE over tasks):

| arm | seeds | diff vs G1 | SE | 95% CI | p | tasks better |
|---|---|---|---|---|---|---|
| replay 50/50 + LoRA r16, lr 1e-4 (`g2_corpus_replay_lora`) | 0,1,2 | **−0.00170** (−0.49%) | 0.00067 | [−0.0031, −0.0003] | 0.022 | 76% |
| full FT, L2-SP 0.003, lr 3e-7 (val-selected over {3e-7,1e-6,3e-6}) | 0 | −0.00119 | 0.00054 | | 0.04 | 71% |

Per seed, replay + LoRA gave −0.0013 / −0.0030 / −0.0008 (best val steps 200 / 700 / 100). Full
FT at lr 1e-6 gave −0.0018 (p 0.06); at 3e-6, val never improved, so step 0 was kept. Two
different recipes reach the same gain, so the data (105 datasets vs 10) is the active ingredient.

**The importance-weighting ablation (the paper's core mechanism): the tilt makes it worse.**
`g3_corpus_tilt_lora` is identical to the uniform replay + LoRA arm except for the SNIS dataset
weights ∝ exp(β·regret). Regret is CRPS against a CatBoost RMSEWithUncertainty reference, with β
set by the ESS rule (target 0.5); a test enforces that this is the only difference.

| | diff | SE | 95% CI | p | tasks favoring first |
|---|---|---|---|---|---|
| tilt vs G1 | −0.00046 | 0.00016 | [−0.0008, −0.0001] | 0.010 | 71% |
| **tilt − uniform** | **+0.00123** | 0.00054 | **[+0.0001, +0.0024]** | **0.035** | 29% |

Per seed, the tilt gave −0.0014 / 0 / 0 vs G1. In seeds 1 and 2 val never went below step 0, so
the released weights were returned; all three uniform seeds improved on val. The tilt was
mechanically active: at step 500 of seed 0, β = 72.7, ESS = 0.500 (on target), and valid = 1.0.
Many batches have all-zero clamped regret (the model beats the reference everywhere, e.g.
synthetic replay batches) and so get uniform weights.

**Milder tilts (2026-09-27): no change.** `g3_corpus_tilt_lora_ess08` / `_ess09` differ only in
the ESS target. The last column is the share of steps whose weights the tilt actually moved.

| ESS target | diff vs G1 | SE | 95% CI | p | tasks better | best steps (s0/s1/s2) | steps tilted |
|---|---|---|---|---|---|---|---|
| 0.5 | −0.00046 | 0.00016 | [−0.0008, −0.0001] | 0.010 | 71% | improved / 0 / 0 | not logged |
| 0.8 | −0.00044 | 0.00021 | [−0.0009, +0.0000] | 0.052 | 71% | 200 / 0 / 0 | 19.1 / 18.6 / 22.1% |
| 0.9 | −0.00044 | 0.00020 | [−0.0009, −0.0000] | 0.045 | 71% | 200 / 0 / 0 | 19.1 / 18.9 / 21.8% (mean ESS 0.98) |

At ESS 0.9 the tilt barely acts (mean ESS 0.98), yet seeds 1 and 2 still return the released
weights while every uniform seed improves. So the tilt − uniform gap is probably seed and
trajectory noise, not the weighting: code reading shows both arms draw identical batches for a
seed, so the small weight differences alone send the runs apart. Either way,
**no tilt strength beats uniform**, and the real-data SFT tilt is closed as a headline (see
`docs/reports/2026-09-27-post-training-report.md`).

**Candidate explanations (untested):**
1. ESS 0.5 halves the effective datasets per step, in a regime where more data is exactly what
   helps.
2. Mean regret is tiny (~0.006), so the ESS rule drives β to ~70 and the weights amplify
   reference noise.
3. The val differences are ~1e-4, so checkpoint selection is noisy for both arms.

Next options: a milder tilt (ESS 0.8–0.9), family-level tilting, and a matched-step comparison.
Test statistics use `paired_task_level`: seeds are averaged per split, and the SE is taken over
the 17 tasks.

### Engineering findings from the rented runs

- **Regret arm "hang."** This was compute, not a deadlock. The CatBoost MultiQuantile reference
  at K=199 costs ~1 min per fit on 22 rows and several minutes on 180, and a refresh needs 128
  fits. The fits ran in joblib workers, so the parent showed ~0 CPU. `RegretBaseline` now
  defaults to CatBoost `RMSEWithUncertainty` (Gaussian, per-row variance, ~1 s per fit).
- **Real-data sampling cost.** It was ~20 s/step because every draw preprocessed the full table
  (up to 5.4M rows). The draw now preprocesses only the sampled rows (bit-identical), with
  optional worker processes and an opt-in `fast_draw` row sampler. G2 now runs at ~1.8 s/step.
- **Memory.** Full fine-tuning peaks at 13–17 GB, so two runs do not fit on one 24 GB card.

---

# Pre-audit runs (2026-07; historical, see the audit banner at the top)

Living record of the paper1 runs, with full configuration. All numbers are
reproducible from the named configs in `experiments/paper1/configs.py` via
`python -m experiments.paper1.run_experiment <config> --seed <s> --device cuda`.

---

## Stage 1: Headline vs. Uniform Control (synthetic prior)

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

### Verdict: null (as expected on this distribution)

Headline ≈ uniform_control within seed noise: the loss gap (0.0015) and regret
gap (0.0010) are an order of magnitude below the seed-to-seed spread (~0.05 loss,
~0.02 regret), and the paired regret Δ flips sign across seeds.

**Mechanism.** ESS ≈ 0.98 ⇒ the SNIS weights are nearly uniform ⇒ β=1 and β=0
are almost the same computation. Regret is small (~0.03) and near-constant across
datasets, so the tilt has nothing to concentrate on.

**Root cause.** On the synthetic prior the model already matches the GBDT roughly
everywhere, there is **no tilted region**. The exploitable regret (and any tilt
gain) lives on real / OOD data, not the synthetic holdout. This is the expected
outcome of the synthetic control, not a failure of the method.

### Caveats

- These are **training metrics on the synthetic prior**, not a held-out benchmark.
  A real-data evaluation (TabArena regret panel) has **not** been run yet.
- Small scale relative to a production run (T4, LoRA r=16, 10 rounds).

---

## Stage 2: Ablations

### `headline_rmse`: RMSE-regret variant (branch `rmse-regret`)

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
- **Tilt signal:** RMSE regret has *more* spread than CRPS regret here:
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
The reference *was* a meaningful share of wall-time, worth keeping for larger
runs. Full 3-seed + real-data comparison still pending.

_Other ablations (oracle, progress, nll, saddle, LoRA-rank sweep, anchor,
learnable prior), to be populated._

---

## Stage 3: Real-data regret panels (does the tilted region exist?)

**Question.** The synthetic Stage-1 comparison was null because the synthetic
prior has no tilted region (regret near-constant, ESS≈0.98). Does a tilted region
exist on **real** data, i.e. datasets where the released TabICL v2 loses RMSE to
a gradient-boosted tree? These panels score the **released checkpoint** in-context
(fit context on train, predict test), reward = RMSE regret vs a CatBoost MSE
reference. Harness: `src/tabzz/eval/tabarena/`, leakage-guarded
(train∩val∩test=∅ asserted per split), per-set sizes reported.

### The three regimes

| regime | source | mean n_train | FM context | `tilted_frac` | `win_rate` |
|---|---|---|---|---|---|
| synthetic prior | TabICLPrior | 256 (seq) | full | **~0** | n/a |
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

1. **A real tilted region exists**, unlike the synthetic prior (~0), real data has
   a non-zero tilted fraction.
2. **Two independent axes inflate it, and they stack:**
   - **non-IID structure**, intrinsically harder even *unstarved*: 0.25 (non-IID)
     vs 0.10 (IID), ~2.5×.
   - **data starvation**, capping the FM's context while the GBDT trains on all
     rows: large IID jumps to 0.56, non-IID (mixed) to 0.50.
3. **On small IID, TabICL v2 is genuinely strong** (~90% win, intrinsic tilt ~10%).
   Its weakness concentrates exactly where BeyondArena says trees win, **non-IID
   and large/starved data**, and much of the *large* tilt is the starvation
   handicap, not intrinsic model quality.

### Caveats
- These score the **released checkpoint**, a baseline, *not* a test of adversarial
  post-training. The tilt-vs-uniform method comparison needs saved post-trained
  checkpoints (not yet wired).
- **Non-IID samples are tiny** (2–5 tasks; BeyondArena has few small non-IID
  *regression* datasets, and 2 large ones skipped on OOM). The **direction is
  robust** (consistent across four independent slices); the exact fractions are noisy.
- Reconstructed leak-safe splits (group-disjoint / time-ordered, asserted at
  generation), not byte-identical to BeyondArena's official folds.
- suite 335 numbers use a capped FM context; the reconstructed BeyondArena IID
  splits are leak-safe but not leaderboard-identical.

---

## Stage: TabPFN-regret tilt vs uniform, method test (2026-07-18)

**Question.** Does post-training with the **TabPFN-v3-regret** tilt (up-weight the
datasets where TabICL loses to the TabPFN foundation model) beat a compute-matched
β=0 uniform control, on **real held-out data**? First run of the tilt as a *method*,
not just a diagnostic.

### Setup
- Configs `tabpfn_{synth,real}_{tilt,uniform}` (reward `regret_tabpfn`, CRPS, round/LoRA-16),
  seed 0, Kaggle T4 (~11 min/train). `RealDataPrior` streams the OpenML dev pool; the
  synthetic arm uses `TabICLPrior`. Checkpoints scored on held-out **BeyondArena-IID**
  (`--reward tabpfn`, `--loaded-checkpoint`), paired over 21 splits / 7 tasks.

### Result: NULL (tilt did not help)
| Comparison | mean CRPS diff | reading |
|---|---|---|
| real **tilt − uniform** | **+0.0008 ± 0.0004** | tilt marginally *worse* (~0.14%), wrong direction |
| tilted-region slice | +0.0008 ± 0.0004 | identical (held-out win-rate vs TabPFN was 0) |
| synth tilt − uniform (control) | +0.0003 ± ~0 | ≈0 → true null, not masked |

The tilt reweighting *fired* (training regret excess: real 0.16–0.43 > synth 0.07–0.13),
but held-out CRPS was unchanged vs uniform.

### Root cause: the base is RANDOM (same-path baseline, important)
`TabICLModel.__init__` constructs `TabICL(...)` with **random weights** (no
`load_state_dict`/download); with `lora_rank>0`, `apply_lora` **freezes that random base**
and trains only LoRA A/B. So the paper1 post-training trains **LoRA on a frozen
randomly-initialized base**, it never loads the released TabICL checkpoint. Same-path
held-out CRPS (`LoadedCheckpointPredictor`, BeyondArena-IID, TabPFN ref = 0.2514):

| model | CRPS |
|---|---|
| untrained baseline (random base + zero LoRA) | **0.7307** |
| real_tilt / real_uniform | 0.5786 / 0.5778 |
| synth_tilt / synth_uniform | 0.5780 / 0.5778 |

### Interpretation (three clean conclusions)
1. **LoRA post-training works**: 0.7307 → ~0.578 (~21%), the scheme *does* improve the
   model, so the machinery is sound.
2. **The tilt adds nothing over uniform**: all four post-trained arms sit at 0.578 within
   ±0.0008. Same random base + compute; same-path comparison ⇒ the null is clean.
3. **Everything is far from released quality (~0.37) and TabPFN (0.25) because the base is
   random.** The harness, as configured, does **not** test "post-train the *released*
   TabICL", the training model must be initialized from the released pretrained weights
   before `apply_lora` for that claim. This is the single change that would make the
   experiment test the intended hypothesis.

### Caveats
- Single seed (0); small held-out (7 tasks / 21 splits).
- Absolute CRPS also carries an eval-**path** difference (`LoadedCheckpointPredictor` uses
  `forward_train` + our preprocessing vs the baseline sklearn wrapper + ensembling), so
  cross-path absolute comparisons are not apples-to-apples; the tilt-vs-uniform diff is same-path.

---

## Stage: TabPFN-regret tilt, PRETRAINED base (2026-07-19)

After fixing the random-init bug (`ModelConfig.pretrained` loads the released
tabicl-regressor-v2; grouped models forward per-dataset), the method test was re-run
from the **actual released model**. Same protocol (BeyondArena-IID held-out, `--reward
tabpfn`, seed 0, 21 splits). TabPFN ref = 0.2514.

| model | held-out CRPS |
|---|---|
| **baseline (untrained lora16 = released)** | **0.2562** |
| real_tilt / real_uniform | 0.4591 / 0.4322 |
| synth_tilt / synth_uniform | 0.4595 / 0.4522 |

Paired tilt − uniform (negative = tilt helped): **real +0.0269 ± 0.0130** (tilt WORSE,
~2 SE); synth +0.0073 ± 0.0116 (worse, within noise).

### Two findings
1. **The regret-tilt does not help, it slightly hurts** (real +0.027 CRPS, ~2 SE;
   synth within noise). Clean negative, same base + compute + eval path.
2. **The LoRA post-training recipe itself catastrophically degrades the released model:
   0.256 → 0.43–0.46** (~70% worse), across *all four* arms (tilt/uniform, real/synth).
   The released TabICL is already ~TabPFN-level on this held-out (0.256 vs 0.254); the
   post-training moves it well off that optimum. **This is the headline: the recipe wrecks
   a near-SOTA model, so the tilt can't be fairly tested until post-training at least
   preserves baseline quality.**

### Likely causes of the degradation (to investigate)
- Distribution shift: post-training on the OpenML dev pool / synthetic prior, evaluated on
  BeyondArena, the model adapts to a different distribution and generalizes worse.
- LoRA hyperparameters (lr, 10 rounds × 100 steps, rank 16, stages icl+head) over-move the
  weights; no anchor (γ=0) to the released model.
- Anti-forgetting: the `headline_anchor` (γ=0.1 distillation) config exists, worth trying
  as the first mitigation.

### Caveats
Single seed (0); 7 tasks / 21 splits; the eval `forward_train` path lacks the released
wrapper's ensembling, but it is identical across all rows here so the comparisons hold.

---

## Stage: D1 φ-reshaping ablation (Section 5), pretraining-time (2026-07-21)

**Question.** After fixing the φ-player fidelity (KL coeff = 1/β, score term ÷N), does
running the φ-player (reshaping the prior) beat an identical-compute frozen-φ control, on
held-out real data? Model = from-scratch regression TabICL (CRPS + monotone head, the D2
substrate); the ablation varies only the D1 reshaping axis.

### Setup
- `reshaping_on` (phi_lr=1e-2) vs `reshaping_off` (phi_lr=0), saddle scheme, seed 0,
  400 steps, `--refresh-every 4` (GBDT regret reference amortized), Kaggle T4.
- Held-out eval on BeyondArena-IID, `--reward crps`, `--loaded-config` (exact from-scratch
  arch), paired over 21 splits / 7 tasks.

### Diagnostics (does φ move?)
Fidelity fix works: `kl_phi` grows on `on` (0 → ~0.005, wandering) and is exactly 0 on `off`.
But `ess` stays 0.95–1.0 throughout both arms, the tilt never sharpens. At 100× phi_lr the
tilt still didn't sharpen (ess flat), so the weak signal is **structural** to the synthetic
prior, not a tuning artifact. When φ *is* pushed hard it drifts toward degenerate datasets
(constant targets, NaN y, three distinct full-scale crashes, each now floored/sanitized),
i.e. "harder" collapses to "pathological", not "harder-but-learnable".

### Result: favorable trend, null by the 2σ bar
| arm | held-out CRPS |
|---|---|
| reshaping_on (φ live) | **0.4693** |
| reshaping_off (φ frozen) | 0.4886 |

Paired `on − off = −0.0192 ± 0.0125` (n=21). Reshaping is ~4% better but only ~1.5σ, does
NOT clear the preregistered |diff| > 2·SE bar → **null**. Notably the *sign is favorable*
(unlike the post-training TabPFN-regret tilt, which was worse). Underpowered: n=21, single
seed, and φ barely moved. A real small effect and noise are both consistent.

### Robustness fixes bundled (surfaced only at full scale with φ moving)
- `RegretBaseline`: constant-target datasets crash CatBoost MultiQuantile → std guard +
  try/except Gaussian floor.
- `LearnableHPPrior`: φ drift can explode the MLPSCM to inf/NaN → sanitize generated data.

### Caveats
Single seed; 7 tasks / 21 splits; φ movement tiny (kl_phi ~0.005). The eval `forward_train`
path differs from the released wrapper's ensembling, but is identical across both arms, so
the paired comparison holds.

---

---

# Post-audit wrap-up (valid)

## Wrap-up: E1 5-seed corpus, E2 running-normalizer tilt, E3 RTFM-style cells (2026-10-05)

Full report: `docs/reports/2026-10-05-wrapup-results.md`. Design:
`docs/design/2026-10-04-wrapup-analysis-paper-design.md`. Raw data in `runs/wrapup/<arm>/`
(gitignored). Stats via `paired_task_level`, 17 BeyondArena IID tasks minus task 31
(`qsar_tid_11`, excluded for all arms and G1, its eval OOMs on a shared A30 and the
checkpoints were pruned), so **n_tasks = 16** everywhere below. G1 = 0.3521 on this 16-task
pool (0.3470 on all 17).

**E1 (real corpus, LoRA r16 + 50/50 replay, 5 seeds, seeds 3–4 new):**

| arm | diff vs G1 | % | 95% CI | p | tasks better |
|---|---|---|---|---|---|
| uniform (`g2_corpus_replay_lora`) | −0.00153 | −0.43% | [−0.00283, −0.00023] | 0.024 | 75% |
| tilt, ESS 0.5 (`g3_corpus_tilt_lora`) | −0.00062 | −0.18% | [−0.00119, −0.00005] | 0.034 | 75% |
| **tilt − uniform** | **+0.00091** | **+0.26%** | **[+0.00017, +0.00165]** | **0.019** | 38% |

5 seeds confirm the 3-seed headline: uniform wins, the tilt wins less, and the tilt is worse
than uniform (now p = 0.019, was 0.035). About 80% of logged steps (seeds 3–4, the only ones
with full per-step logs) have zero clamped regret; on the ~20% that are tilted, regret is tiny
(~0.006) and the ESS=0.5 rule drives β into the hundreds/thousands (median 42–101, max
1,015–5,762). 3 of 5 tilt seeds return the released weights at early stopping; every uniform
seed improves on val.

**E2 (synthetic oracle tilt, running normalizer Ẑ, β fixed at 4.142, weights truncated at 20×
before the Ẑ update, 5 seeds, seeds 3–4 new for the uniform control):**

| arm | diff vs G1 | % | 95% CI | p | tasks better |
|---|---|---|---|---|---|
| synth uniform (`s_synth_uniform_full`) | −0.00164 | −0.47% | [−0.00321, −0.00008] | 0.040 | 75% |
| E2 tilt, running-Z (`s_synth_oracle_tilt_rn`) | −0.00160 | −0.46% | [−0.00299, −0.00022] | 0.026 | 75% |
| **E2 tilt − synth uniform** | **+0.00004** | **+0.01%** | **[−0.00029, +0.00037]** | **0.793** | 62% |
| old per-batch-SNIS tilt (3 seeds, pre-fix) − G1 | −0.00159 | −0.45% | [−0.00294, −0.00025] | 0.024 | 75% |
| old SNIS tilt − synth uniform (3 seeds) | +0.00001 | +0.00% | n/a | 0.942 | 62% |

The running-normalizer fix does not change the verdict: the pre-fix (per-batch SNIS) and
post-fix tilts both land on the same null against uniform. The instability the fix targets is
real, `logs/s0_train_untruncated_z.log` concatenates two attempts: the first crashed on an
unrelated device-placement bug right after the step-0 validation, before any training step;
the second ran steps 1–57 and was stopped deliberately (SIGTERM) once the instability below
was visible, to apply the fix, it did not crash. It shows log_z jumping 0.964 → 5.713 between
steps 9 and 17 after one high-reward batch, with w_max hitting the 20× cap and every later
weight collapsing to ~1/50–1/100 of uniform. Post-fix, w_max sits near the cap in
every seed (median 3.0–3.5, max 19.3–19.7), cap_frac > 0 on 1.3–3.9% of steps, khat (PSIS)
exceeds 0.7 on 19–61% of steps (seed-dependent), and log_z stays in [0.89, 1.09] throughout.
Best val step is never 0. Mean coverage (cov50/80/95) is unchanged by the tilt (0.518/0.821/0.956
vs. 0.515/0.818/0.956 uniform).

**E3 (RTFM-style unanchored tilt over 12 generator-setting cells, 9 `mlp_n{0,1,2}_i{0,1,2}`,
3 `tree_n{0,1,2}`; π_k ∝ exp(β ḡ_k), one cell drawn per batch, 5 seeds each, vs. the
cells-uniform control, same base cell distribution):**

| arm | diff vs G1 | % | 95% CI | p | tasks better |
|---|---|---|---|---|---|
| cells-uniform control | −0.00156 | −0.44% | [−0.00300, −0.00013] | 0.034 | 75% |
| E3b, oracle reward (`s_synth_rtfm_oracle`) | −0.00158 | −0.45% | [−0.00293, −0.00024] | 0.024 | 75% |
| E3a, GBDT reward (`s_synth_rtfm_gbdt`) | −0.00159 | −0.45% | [−0.00310, −0.00007] | 0.042 | 62% |
| **E3b − cells-uniform** | **−0.00002** | **−0.01%** | **[−0.00021, +0.00017]** | **0.819** | 56% |
| **E3a − cells-uniform** | **−0.00002** | **−0.01%** | **[−0.00017, +0.00012]** | **0.758** | 50% |
| E3b − E3a | +0.00000 | n/a | [−0.00025, +0.00025] | 0.993 | 62% |
| E2 (tilt_rn) − E3b (anchored vs. unanchored, same oracle reward) | −0.00002 | n/a | [−0.00024, +0.00020] | 0.859 | 50% |

(E3's two arms are paired with the cells-uniform control by seed index only, each arm draws
its own batch stream, unlike E2, which shares a batch stream with its uniform control. The
E2-vs-E3b row is a one-off `paired_task_level` call, not part of `final_stats.py`.)

Both RTFM-style arms are indistinguishable from the cells-uniform control, from each other, and
from E2. π never collapses (final entropy 79–88% of the 12-cell max in every seed, both arms).
**E3b (oracle) consistently concentrates on the lowest-noise MLP cells** (`mlp_n0_*`, 25–36%,
all 5 seeds), oracle regret is never exactly zero. Whether the cells it rewards most hold learnable or
unlearnable instances was not measured per cell (note added 2026-12; earlier wording said
"most learnable", which the data do not show). **E3a (GBDT) consistently concentrates on the highest-noise
tree cells** (`tree_n2`, 27–36%, all 5 seeds), but `gbar_tree_n2` (0.0008–0.0016) is the same
order of magnitude as every other cell's `gbar`, the signal is ~0.001 CRPS, i.e. noise. GBDT
regret is exactly zero on 45–64% of logged steps. Both arms' identical eval outcome, despite
concentrating on opposite ends of the noise spectrum, is consistent with neither reward
carrying real signal. Calibration is unchanged (cov50/80/95 ≈ 0.511–0.512/0.816–0.818/
0.955–0.956 for both arms, vs. 0.514/0.817/0.955 for the control).

### Verdict

Continued training helps a little from either real or synthetic data (−0.43% to −0.47%, 5
seeds, all p < 0.05). No weighting scheme, real-data regret, synthetic oracle regret with an
anchored running-normalizer tilt, or either RTFM-style unanchored cell tilt (GBDT or oracle
reward), beats its matched uniform control; on real data the tilt is measurably worse
(+0.26%, p = 0.019). On synthetic data every tilt-vs-uniform comparison is a true null, with
CIs tight enough to rule out a meaningful effect in either direction: ≤0.0007 wide for the old
SNIS tilt (0.00062) and E2 (0.00066), ≤0.0004 wide for E3a (0.00029) and E3b (0.00038). The
real-data SFT tilt and the synthetic oracle/RTFM tilts are all closed as headlines; see the
report for the full diagnosis (GBDT regret ≈ 0, oracle regret favours low-noise cells whose learnability is unmeasured,
tiny real-data regrets blow up β).

## Probes of the oracle regret gap (run 2026-09-29/30; recorded 2026-10-05)

One-off probes of the released `tabicl-regressor-v2` against the cause-conditional oracle on the
synthetic prior (local laptop GPU, `--device cuda`). Gap = ℓ_θ − ℓ_orc (unclamped unless noted).
The output below is copied verbatim (numbers) from the probe logs, which were written to a
session scratchpad and are otherwise not kept. These are the numbers the paper's probe table uses
(`paper/adversarial-post-training.tex`, Table `tab:probes` and Appendix `app:probes`).

### Difficulty (`python -m experiments.paper1.difficulty_probe --instances 300 --reps 3`, commit ae6af62)

- 300 instances × 3 reps, 300/300 valid.
- Gap mean 0.1403; between-instance sd 0.1627; within-instance sd 0.0222; clamped g mean 0.1440.
- ICC(1): gap 0.959; clamped g 0.956; rank(gap) 0.926.
- By group: MLP non-causal n=109, gap 0.2041, ICC 0.958; MLP causal n=110, gap 0.1036, ICC 0.969;
  tree n=81, gap 0.1043, ICC 0.887.
- CV R², HPs → instance-mean gap: boosting 0.082, ridge 0.193. HPs → single-draw gap: boosting
  0.094, ridge 0.218.
- Top HPs (boosting importance): init_std 0.27, noise_std 0.22, mlp_dropout_prob 0.11,
  hidden_dim 0.10, num_features 0.07, tree 0.07.

### Learnability (`python -m experiments.paper1.learnability_probe --instances 200`, commit 4035dc6)

200 instances of 2,304 rows, 200/200 valid. Mean gap by context n (quartiles by gap at n=512, 50
instances each):

| group | n=128 | n=512 | n=2048 | shrink 128→2048 |
|---|---|---|---|---|
| all | 0.1887 | 0.1446 | 0.1207 | 36% |
| Q1 easiest | 0.0221 | −0.0049 | −0.0106 | 148% |
| Q2 | 0.0841 | 0.0402 | 0.0252 | 70% |
| Q3 | 0.2152 | 0.1569 | 0.1246 | 42% |
| Q4 hardest | 0.4335 | 0.3863 | 0.3438 | 21% |
| MLP non-causal (72) | 0.2491 | 0.2031 | 0.1818 | 27% |
| MLP causal (56) | 0.1659 | 0.1276 | 0.1062 | 36% |
| tree (72) | 0.1461 | 0.0994 | 0.0710 | 51% |

- Hardest quartile: 80% of instances keep >80% of their 512-row gap at n=2048.
- Spearman(gap@512, absolute drop 512→2048) = 0.54.

### Hardness (`python -m experiments.paper1.hardness_probe --instances 400`, commit 4035dc6)

400 instances, T=512. Spearman with the gap, and medians in the easiest (Q1) / hardest (Q4)
quartile:

| property | Spearman | Q1 | Q4 |
|---|---|---|---|
| orc_r2 | 0.72 | −0.032 | 0.998 |
| orc_crps | −0.67 | 0.547 | 0.017 |
| hetero | 0.29 | 0.131 | 0.265 |
| nonlin | 0.25 | −0.074 | −0.022 |
| knn_r2 | 0.22 | −0.082 | −0.007 |
| rf_r2 | 0.21 | −0.086 | 0.033 |
| y_unique | −0.16 | 1.000 | 1.000 |
| y_kurt | 0.16 | 3.074 | 3.751 |
| y_skew | 0.13 | 0.124 | 0.349 |
| icl_r2 | 0.12 | −0.016 | 0.024 |
| lin_r2 | 0.12 | −0.004 | 0.004 |
| rf_minus_icl | 0.11 | −0.061 | −0.047 |
| n_feat | 0.07 | 10.000 | 11.000 |
| orc_skew | 0.06 | 0.312 | 0.325 |
| cat_share | −0.04 | 0.000 | 0.000 |

- Group share in the hardest quartile vs overall: MLP causal 35% vs 36%; MLP non-causal 38% vs
  35%; tree 27% vs 28%.
- CV R² of the gap from all properties 0.908; without TabICL-derived properties 0.907. Top
  (boosting importance, no TabICL-derived): orc_r2 0.52, rf_r2 0.30, y_kurt 0.07, orc_crps 0.04,
  knn_r2 0.02, y_skew 0.02. Note: orc_r2 and orc_crps are oracle-derived (orc_crps is a term of
  the gap), so this R² is close to circular.

**Reading.** Difficulty is an instance property (ICC 0.96) that HPs explain poorly (R² ≤ 0.22).
Hard instances stay hard with 4× more context, and are near-noiseless for the oracle (R² 0.998)
while RF/kNN/linear/TabICL explain about none of the variance. The gap is not concentrated in
causal MLP datasets, so it is not the causal information gap of the cause-conditional oracle.
