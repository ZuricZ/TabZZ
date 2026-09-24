# D1 audit, fixes and repositioning: design

Date: 2026-09-24 · Status: **approved 2026-09-24** · Goal agreed with the user: **a publishable paper**.

Companion docs:
- `docs/research/2026-09-24-literature-comparison.md` (every citation checked against its source)
- memory `d1-audit-2026-09-24`

This spec records everything from the 2026-09-24 audit session:
- what is broken;
- what is conceptually weak;
- what the literature already covers;
- the agreed repositioning;
- the fix-first plan.

Phase 1 (all bug fixes) is the only phase to implement next. Phases 2–3 are recorded here so that
decisions are not lost, and they will get their own plans.

---

## 1. Summary

- **No earlier D1 result tested the method.** The tilt was a no-op (β=1 on g≈0.03 gives ESS≈0.997).
  Post-training memorized 160 datasets, which caused the 0.256→0.43 degradation. The reshaping prior
  started far outside its intended range. The eval could only detect effects of about 0.054 CRPS.
- **The idea still has real conceptual weaknesses once the bugs are fixed** (§4). Dataset-level
  hardness tilting on the model's own prior has almost no signal, and the reweighted objective
  depends on outcomes.
- **Agreed repositioning (§6):**
  - The headline is a **regret-driven adaptive mixture over prior families**, with cross-fitted
    regret and a KL/ESS trust region.
  - It is evaluated against a uniform mixture, fixed weights (Mitra-style) and a fixed curriculum
    (O'Prior-style) at matched compute.
  - We report **tail and worst-regime metrics** as well as the mean.
  - A post-training variant uses a Real-TabPFN-style recipe.
- **The first step is to fix every bug in §3 (Phase 1)** before running any further experiment.

## 2. Context: what was run and what it showed

| Experiment | Branch | Reported result | Status after audit |
|---|---|---|---|
| Stage-1 headline vs uniform, synthetic prior | master | tilt ≈ uniform | **Invalid**: β=1 makes the tilt a no-op (F4); the training loss column is on memorized batches (F1) |
| TabPFN-regret tilt, random base | tabpfn-reference | null | **Invalid**: base model was random (already fixed), plus F1, F2, F4 |
| TabPFN-regret tilt, released base | tabpfn-reference | tilt − uniform = +0.027 ("≈2σ worse"); every arm degrades 0.256→0.43–0.46 | **Invalid**: the degradation is F1 plus F2 (GPU probe below). With task-level SE the tilt effect is +1.4σ, not significant |
| φ-reshaping on/off, from scratch | feat/reshaping-fidelity | on 0.469 vs off 0.489 ("1.5σ") | **Invalid**: φ₀ is wrong (F5), the prior has no HP diversity (F6), models are barely trained (featureless CRPS ≈ 0.56); task-level SE gives about 1σ |
| Signal-regret tilt, "weighted I(D) > unweighted" | decoupled-icl | positive | **Close to a tautology**: both the weight and I(D) grow with signal variance. It held at step 0 with an untrained model, and there is no control arm |
| "No tilted region on the synthetic prior" | memory note | regret ≤ 0 almost everywhere | **Partly an artifact** of `hp_dict={}` (F6) and the fixed β (F4). It is partly real too: a near-Bayes PFN on its own prior (§4.2) |

**GPU probe (released v2, LoRA-16, lr 1e-4, 100 steps, held-out synthetic CRPS):**

| Setup | Held-out CRPS, before → after | Change |
|---|---|---|
| Same batch reused (current) | 0.423 → 0.589 | +39% |
| Same batch, only LoRA A/B trainable | 0.412 → 0.555 | +35% |
| **Fresh batch every step** | 0.436 → 0.408 | **−6.5%** |

The probe scripts are in the session scratchpad (`probe.py`, `probe_fresh.py`).

## 3. Bugs and defects: Phase 1 fix list

Severity levels:
- **A**: invalidates results.
- **B**: biases results.
- **C**: correctness or hygiene.

Every fix gets a failing test first (TDD, `tests/test_<module>.py`).

### F0. Unify the two training paths (decided 2026-09-24)

**The problem.** Master has two paths, selected by `update=` in `experiments/paper1/configs.py`:

| | `update="round"` (fine-tuning) | `update="saddle"` (pretraining + reshaping) |
|---|---|---|
| Scheme | `RoundBasedScheme` | `AlternatingScheme` |
| Starting weights | released v2 | random |
| What the adversary does | reweights datasets inside a batch; φ frozen | reweights **and** moves the prior's HPs φ (REINFORCE) |
| Paper section | post-training collapse (three freezes) | the general game |

- **Starting weights are tied to the scheme.** `configs.py:233` sets `pretrained = update == "round"`.
  So "released weights + moving prior" and "random weights + reweighting only" cannot be expressed.
- **One config is dead.** `prior="learnable", update="round"` (`configs.py:402`) has a learnable φ
  that the round scheme never updates.
- **After F1 the loops are nearly identical.** Round becomes "saddle with φ frozen and the reward
  refreshed every k steps".
- **The Phase-3 headline fits neither.** It needs released weights with a moving family mixture.

**Fix: one `TrainingScheme` with three independent settings.**

| Setting | Values |
|---|---|
| `init` | `scratch` \| `released` |
| `data` | `synthetic` \| `real` |
| `adversary` | `none` (uniform) \| `reweight` (tilt inside the batch, φ frozen: today's round) \| `reshape_hp` (REINFORCE on continuous HPs: today's saddle) \| `reshape_family` (exponential weights over generator families; interface in Phase 1, families in Phase 3) |

One loop, each step:
1. Draw a fresh batch from the (tilted) prior.
2. If a reward refresh is due (`reward_refresh_every`), recompute the cross-fitted regret with a
   frozen θ snapshot and the reference, then solve β by ESS.
3. θ step: weighted loss or weighted resampling, plus the anchor.
4. The adversary step dispatched by `adversary`.
5. Logging.

The fixes F1, F3, F4, F7, F8, F9, F12 and F13 are implemented once, in this loop. Constraints:

- **The reward and the adversary are two separate Strategies**, following the repo's Strategy-seam
  pattern. The interface must admit an **APT-style trainable SCM adversary** later without another
  refactor (decided 2026-09-24).
  - `Reward`: `__call__(model_out, batch, reference) -> Tensor (B,)`, plus a `differentiable: bool`
    declaration.
    - GBDT or TabPFN regret: not differentiable.
    - Raw loss, regret against a frozen θ₀ copy, or regret against a closed-form ridge/GP
      reference fitted on the context: differentiable in (X, y).
  - `Adversary`: `mode: "closed_form" | "reinforce" | "pathwise"`, with `sample(n, gen) -> Batch`,
    `tilt_weights(g) -> Tensor`, `step(ctx) -> dict`, `reset()` and `state_dict()`.
    - `none` and `reweight` are closed_form.
    - `reshape_family` is closed_form (exponential weights).
    - `reshape_hp` is reinforce, or pathwise with `reparam=True` (the existing `DifferentiableMLPSCM`).
    - A future **APT-style neural/SCM-weight adversary** is pathwise.
  - **The pathwise contract** (the loop enforces it):
    - Draw a fresh, graph-attached batch every step; reward caching is off.
    - The θ step uses a **detached** copy of the batch.
    - `ctx` carries the attached batch and a model-forward callable. The adversary computes and
      *ascends* its own objective with θ frozen for that step.
    - The generator never receives θ-step gradients, and θ never receives adversary gradients.
  - **Build-time validation** (this generalizes F10):
    - `pathwise` requires `reward.differentiable`.
    - `reinforce` requires a `log_prob`.
    - An invalid combination raises `ValueError`.
  - `reset()` supports APT-style periodic reinitialization (`adversary_reset_every`, default off).
- **What does not carry over to a pathwise neural adversary** (record for later):
  - The data-space KL/ESS trust region: the KL between two neural generators is intractable. The
    substitutes are a weight-space anchor (L2 to the initial weights), a data-space MMD penalty,
    or resets.
  - The GBDT-regret reward: not differentiable. Use a differentiable reference or the denoised
    signal regret (§4.7 S1).
  - A known risk: the pathwise gradient is weak under feature standardization (see memory
    `reparam-phase-b-not-wired`).
- The APT adversary itself is **out of scope for Phase 1**. Only the interface and the insurance
  test are built.
- `TiltedPrior` stays the D1 Decorator. The CLAUDE.md invariant on
  `TiltedPrior.sample`/`module.training` is kept.
- The old `update="round"` and `update="saddle"` configs become **named presets** that map onto the
  new settings. Their tests keep passing, and previously run experiments stay reproducible (with the
  bugs fixed, so their numbers will change).
- `RoundBasedScheme` and `AlternatingScheme` are deleted once the presets pass. There is no
  long-lived duplicate code.
- Remove the dead `learnable + round` config.
- Update the CLAUDE.md architecture table (Facade: `training/scheme.py`) to match.

*Tests:*
- **Preset equivalence:** each preset, at seed s with the bugs fixed, builds the same settings as the old flag.
- **Independent settings:** `init=released` with `adversary=reshape_hp` builds and takes a step.
- **Uniform is uniform:** `adversary=none` gives weights that are exactly uniform.
- **Frozen φ:** under `reweight`, φ does not change after N steps.
- **Pathwise insurance test.** A toy linear SCM with learnable weights, run as a `pathwise`
  adversary with a differentiable reward, must satisfy three checks:
  - the generator gets a nonzero *ascent* gradient;
  - θ gets no gradient through the generator, and the generator gets no gradient from the θ step;
  - `reset()` restores the initial weights.
- **Real pathwise path:** `reshape_hp` with `reparam=True` runs through the same pathwise contract.
- **Validation:** `pathwise` combined with GBDT regret raises `ValueError`.

### A: invalidates results

**F1. Round scheme reuses one batch for 100 steps.** `training/scheme/round_based.py:135-151`; `configs.py:149` (rounds=10, steps_per_round=100, B=16 → 160 datasets in total).
- *Fix:* a "frozen reward" means **a frozen scorer (θ_round snapshot and reference), not a frozen batch**.
  - At the start of each round, pre-sample `batches_per_round` fresh batches, score each once
    under `no_grad` with θ_round, and cache (batch, weights).
  - The inner loop consumes each cached batch at most `max_reuse` times (default 1).
  - Add `RoundConfig.batches_per_round` and `RoundConfig.max_reuse`.
- *Also add* `RoundConfig.weighting: "loss" | "resample"`. `resample` draws datasets with probability
  ∝ w and then takes an unweighted mean. This is the standard remedy for importance weights fading
  in over-parameterized nets (Byrd & Lipton 2019).
- *Test:* over one round, no batch object is used more than `max_reuse` times.
- *Test:* `resample` with uniform w matches `loss` in expectation.
- *Test:* the frozen-weights ↔ batch-slot correspondence is kept.

**F2. "LoRA" leaves ~94% of trainable weights un-adapted.** `adapters/lora.py:76-91` freezes only `col_embedder` and `row_interactor`. The `tf_icl` in_proj, norms, attention-scaling MLPs, `y_encoder` and the decoder all stay trainable: 11.5M of 12.3M parameters on the released model.
- *Fix:* add `ModelConfig.trainable: "lora" | "full" | "head"`.
  - `lora` freezes every parameter except the LoRA A/B matrices, and wraps the released decoder's
    `nn.Linear` layers when `"head"` is in `target_stages`.
  - `full` is an explicit full fine-tune.
  - The default is `lora`, which keeps the name honest.
- *Test:* with `trainable="lora"`, the trainable-parameter count equals the sum of the A/B sizes.

**F3. No anchor: γ>0 raises `NotImplementedError`.** `round_based.py:143-147`.
- *Fix:* implement `RoundConfig.anchor: "none" | "l2sp" | "distill"` with weight `gamma`.
  - `l2sp`: γ·‖θ − θ₀‖² over trainable parameters (Real-TabPFN used α=0.003).
  - `distill`: γ·d_C²(Q_θ, Q_θ₀), the paper's Eq. "final". It uses a frozen θ₀ copy and a CRPS
    distance between the two quantile vectors on the same batch.
    - Implemented as squared 2-Wasserstein between quantile functions (same minimizer as d_C², cheap); see anchors.py.
  - Honour `refresh_reference` (re-snapshot θ₀ each round).
  - It is implemented once in the unified loop (F0), so every `adversary` gets it.
- *Test:* L2SP anchor reduces drift (anchors to parameters).
- *Test:* Distill anchor penalty grows as model diverges from reference (anchors to outputs).
  - Note: The original test_distill_reduces_drift was replaced because anchoring to a zero-init reference during training from scratch creates conflicting gradients (CRPS pulls toward data fit; distill pulls toward bad predictions), causing numerical instability. The new test verifies the penalty behavior is correct.
- *Test:* with γ=0 the behaviour is identical to the current code.

**F4. The tilt is a no-op: β is fixed at 1 while g is about 0.03 CRPS.** `config/base.py:90,106` default to `beta_mode="fixed"`; `configs.py:243` sets β=1. The ESS solver caps β at 20 (`priors/tilt.py:89`), and that cap is hit in about 27% of batches. `kl_budget` / `beta_from_kl_budget` are never used.
- *Fix:*
  - Default `beta_mode="ess"` with `ess_target_frac=0.5` for every tilt arm. Uniform arms keep β=0.
  - Replace the fixed cap with bracket doubling up to 1e4, and log when the bracket saturates.
  - Log the realized ESS fraction, KL(p̃‖p) and the maximum weight every refresh.
  - Keep `fixed` available only for explicit ablations.
- *Test:* on g with mean 0.03 and B=16, the solved β gives ESS/B = 0.5 ± 0.02.
- *Test:* β is 0 when g is constant.

**F5. LearnableHPPrior φ₀ is exponentiated twice.** `priors/learnable_hp_prior.py:76` stores `(hi−lo)/4` into `*_log_std`, and `:145` then applies `.exp()`. The log-space sd becomes 7.4 for noise_std (intended 2.0). About 25–29% of draws exceed `max_mean`, and noise_std reaches up to 8e8.
- *Fix:*
  - Initialize with `log((hi−lo)/4)`.
  - Port the truncation to `[lower_bound, max_mean]` from decoupled-icl `2c15f3c` to the
    REINFORCE path. Truncate the log-prob to match: a truncated-normal log-prob, or else the score
    is biased.
  - Tighten `hp_guards.py:303` `CLAMP_BOUNDS` for `*_log_std`.
- *Test:* at φ₀, 2000 draws all lie in the band, and the median and IQR match upstream's `HpSampler`
  for the same HP within 10%.
- *Test:* the log-prob accounts for truncation.

**F6. The `tabicl` prior has no HP diversity.** `adapters/tabicl_prior.py:101` passes `hp_dict={}`, so every MLP-SCM uses init_std=1, noise_std=0.01, 6 layers, hidden 20 and Tanh (`scm_factory.py:54-71`). Tree-SCM uses extra-trees rather than xgboost.
- *Fix:* sample `hp_dict` per dataset from upstream `HpSamplerList(DEFAULT_SAMPLED_HP)`, reached
  through the adapter (the third_party rule is respected).
  - Use xgboost for Tree-SCM when it is installed, falling back to extra-trees with a warning.
  - Record the sampled HPs on the batch for diagnostics.
- *Test:* over 200 datasets, the sampled noise_std, init_std and num_layers each have variance > 0
  and stay in the upstream ranges.

**F7. Regret rewards degenerate data.** For a constant or zeroed target (NaN→0 at `learnable_hp_prior.py:274-275`, the zero fallback at `scm_factory.py:177`), the Gaussian floor sd is 1e-6, so the reference CRPS is about 2e-7 and g ≈ the model's CRPS. This is why φ drifted to pathological data.
- *Fix, in two layers:*
  1. The prior **rejects and resamples** datasets whose train-y std is below a threshold or which
     contain non-finite values, up to K retries, then drops them. Log the rejection rate as a
     degeneracy metric for φ.
  2. `RegretBaseline` marks any dataset that still reaches the floor path as **unscorable**: g=0
     and a `valid` mask. It is excluded from the REINFORCE advantage, and its tilt weight is
     computed as if g=0.
- *Test:* a constant-y dataset gets g=0 and valid=False.
- *Test:* a prior with high noise_std never emits non-finite y.

**F8. Regret is computed on the same test rows the loss is scored on (outcome-dependent weights, §4.1).**
- *Fix:* **cross-fitted regret**. Split each dataset's query rows into disjoint `score` and `loss`
  halves, with a seed-fixed permutation.
  - g is computed on `score` only (both model and reference, with the same context).
  - The training loss uses `loss` rows only. The train/context rows are unchanged.
  - Config: `TiltConfig.cross_fit: bool = True` and `RoundConfig.cross_fit: bool = True`.
- *Test:* the row indices used for g and those used for the loss are disjoint.
- *Test:* with cross_fit=False the old behaviour is reproduced.

### B: biases results

**F9. ProgressBaseline is never updated.** `ProgressBaseline.update()` is never called anywhere, so it always returns zeros and `headline_progress` equals `oracle`.
- *Fix:* call `update()` after each θ step in both schemes, or remove the config if it is unused.
  We keep it, as the fallback arm for non-proper losses.
- *Test:* after several steps with decreasing loss, the baseline output is non-zero.

**F10. The reparam pathwise term climbs raw model loss, not regret.** `training/scheme/alternating.py:~380-384` detaches the reference and clamps it, so ∇φ = ∇φ ℓθ, and it is zero wherever the model wins.
- *Fix:* raise an error when `reparam=True` is combined with any reference-based reward. Pathwise
  regret is impossible because the GBDT reference is not differentiable in φ. Phase B is out of
  scope; document why.
- *Test:* building that combination raises `ValueError`.

**F11. The φ optimizer is AdamW with weight_decay=0.01.** `experiments/paper1/run_experiment.py:80`. This decays φ toward 0 rather than toward φ₀, and only in the arm with phi_lr>0.
- *Fix:* use Adam with weight_decay=0. The KL trust region already anchors φ to φ₀.
- *Test:* the config round-trip gives the φ optimizer weight_decay 0.

**F12. The REINFORCE score includes HPs that don't affect the sample.** MLP-only HPs are scored for tree-SCM datasets, and classification-only HPs are scored for regression.
- *Fix:* mask each dataset's log-prob to the HPs actually consumed by its SCM type and task.
- *Test:* for a tree-SCM draw, the log-prob gradient on MLP-only φ entries is zero.

**F13. The ESS-mode β lags in the alternating scheme.** `alternating.py:~290-292` applies the previous batch's β.
- *Fix:* solve β on the current g before computing the weights.
- *Test:* β is a pure function of the current batch's g.

**F14. Runs are not reproducible, so "paired" arms don't share a data stream.** The same seed gives step-0 loss 0.6920, 0.6954, 0.6959 and 0.7115 across four logs. The global numpy RNG is used in `tabicl_prior.py` (`np.random.randint`) and `scm_factory.py` (`np.random.choice`), and joblib workers are unseeded.
- *Fix:*
  - Thread a `np.random.Generator`, derived from the run seed and step index, through prior
    sampling and SCM construction.
  - Seed each joblib worker from it.
  - Arms that should share data draw from the same seeded stream. A φ-dependent arm unavoidably
    diverges, so document that.
- *Test:* two runs with the same seed give bit-identical first 3 batches (CPU).

**F15. Train and eval standardize y differently.** In the synthetic training path, `Reg2Cls` standardizes y over train and test rows together (`scm_factory.py:160`, upstream `_reg2cls.py`). Eval standardizes with train-only statistics.
- *Fix:* add an adapter-side override that re-standardizes y with train-row statistics after Reg2Cls.
  Never edit third_party.
- *Test:* after generation, the train rows have mean 0 and sd 1, and the test rows are not used in
  the statistics.

### C: eval and measurement hygiene

**F16. Standard errors treat 21 correlated splits (7 tasks × 3 folds) as independent.** `experiments/local/compare_reshaping.py:22`; `compare_tilt_uniform.py:28`.
- *Fix:* a shared `eval/stats.py` that averages per task first, then computes paired SE over tasks.
  Add a task×seed mixed-effects option, bootstrap CIs over tasks, and report the minimum
  detectable effect.
- *Test:* on synthetic data with a task effect, the task-level SE is larger than the per-split SE.

**F17. Criterion B selects the "tilted slice" from the uniform arm's own test CRPS.** `compare_tilt_uniform.py:40`. This is outcome-dependent selection.
- *Fix:* pre-register slices from **released-model regret on dev folds only**, and freeze them in a
  JSON file before any arm is evaluated.
- *Test:* slice membership does not depend on any arm's outputs.

**F18. The predictors are not compared on equal footing.**
- *The mismatches:*
  - TabPFN runs with `n_estimators=8` (`priors/baselines/tabpfn.py:63`), while TabICL eval has no
    ensembling.
  - The references predict 49 quantiles with flat tails (`regret.py:89,111`).
  - HistGBR's σ comes from in-sample residuals, which makes it overconfident.
- *Fix:*
  - Use one ensembling setting for every predictor, chosen explicitly and recorded in the output.
  - Raise the reference quantiles to 199 and extrapolate the tails linearly.
  - Estimate the HistGBR σ from K-fold out-of-fold residuals.
- *Test:* on data where the model and the reference predict identically, their CRPS is equal to within 1e-4.

**F19. Overlap between the dev pool and the eval set was never checked.** OpenML suite 335 vs BeyondArena.
- *Fix:* assert disjointness by OpenML dataset id and by a content hash of (n, d, column stats) at load time.
- *Test:* a deliberately overlapping fixture raises an error.

### Non-code corrections (also part of Phase 1)

- **D1. Annotate `experiments/paper1/RESULTS.md` on every branch.** Mark the invalidated results
  and give the reason (the §2 table).
- **D2. Fix the paper.**
  - `paper/adversarial-post-training.tex:108` miscites Mitra as real-data continued pretraining.
  - Add PAIRED, Graves et al., O'Prior, Structural Coverage, Real-TabPFN(-2.5), TabDPT, Arnold
    et al., DR-MAML, TR-MAML, Wang et al. KDD 2025, and Byrd & Lipton.
  - Soften "exact" / "guarantee" as the referee report asks.
  - The claim that regret avoids degenerate data must be marked as unproven until Phase 3 shows it.
- **D3. Update the memory notes** that are now wrong:
  - "post-training counted out" in `tabpfn-tilt-method-test-status`;
  - "no tilted region" in `no-tilted-region-on-synthetic-prior`;
  - the "signal regret selects learnable" note.

### Branch layout (no consolidation needed)

The branches are **stacked, not parallel**: `feat/reshaping-fidelity` was branched from the tip of
`tabpfn-reference` (`f581bbf`), so it already contains every `tabpfn-reference` commit
(`git merge-base --is-ancestor` confirms).

```
master ── tabpfn-reference (f581bbf) ── feat/reshaping-fidelity (tip)
   └── (23 commits behind) ── decoupled-icl
```

| Branch | What it holds | Plan |
|---|---|---|
| `feat/reshaping-fidelity` | Everything below, plus the φ-reshaping fidelity fixes, degenerate-data guards, `--max-steps` etc. | Base of `fix/d1-audit` |
| `tabpfn-reference` | Pretrained loading, `RealDataPrior`, `LoadedCheckpointPredictor`, Kaggle weights pipeline, grouped `forward_train` for the pretrained model | Already included in the branch above; nothing to merge |
| `decoupled-icl` | Signal/noise heads, privileged labels, `SignalRegretBaseline`, truncation fix `2c15f3c` | **Not merged.** Port only `2c15f3c`'s intent via F5 now. Port the privileged-label adapter + `f_signal` + `informativeness.py` in Phase 3 (§4.7) |

**Why one codebase, even though the experiments differ.** Post-training on released weights and
from-scratch φ-reshaping are different *experiments*, but not competing *code*. Each adds configs,
priors and arms without altering the other's path, and they are selected per run by config. Phase 1
fixes touch both (F1/F2/F3 the post-training path; F5/F6/F10–F12 the φ path). Both must be re-run on
the same fixed code so that the arms are comparable. Which approach works is decided by the §6.3
experiments, not by branch.

- Create `fix/d1-audit` from `feat/reshaping-fidelity` and do F0 (unified scheme) first, then F1–F19 as separate commits on top of it.
- The uncommitted `paper/` changes on the current branch are the user's; commit or stash them first.
- Stale branches `feat/post-training`, `feat/pretrain-shaping` and `rmse-regret` are 0 ahead of
  master and can be deleted.

### Phase 1 exit criteria

1. Every one of F0–F19 has a test that failed first and now passes. The fast and slow suites are green.
2. **Smoke, local tiny config:** a tilt run logs ESS ≈ 0.5, g has non-zero spread, and the degenerate
   rejection rate stays below 5% at φ₀.
3. **Gate G1 (lr=0), on a T4:** post-training the released v2 at lr=0 and evaluating through the
   checkpoint path reproduces 0.2562 ± 0.001 on the current eval set.
4. **Gate G2 (non-destructive uniform post-training), on a T4.** Recipe:
   - fresh batches, `max_reuse=1`;
   - `trainable=full` at lr 1e-6 to 1e-5 or `trainable=lora`;
   - `anchor=l2sp`;
   - Real-TabPFN-style budget.

   Pass condition: held-out CRPS no worse than the released model + 1 task-level SE.
   **If G2 fails after a small lr/γ sweep, stop and re-plan: the post-training variant is dead.**

## 4. Conceptual issues (these survive the bug fixes)

1. **The weights depend on the outcome (fixed by F8).** w(D) is computed from the same y_test that
   the loss scores. So the optimum is p(y|D_tr,x)·E[w|y,…]: skewed toward surprising outcomes, and
   not the posterior predictive of any prior. Strict propriety of CRPS gives no protection once w
   depends on y. Cross-fitting restores w ⊥ y_loss | D_tr.
2. **On its own prior, a near-Bayes PFN has ~no regret against a GBDT.** The reference can win only
   through finite-sample noise or capacity/context limits (the tree-SCM, large-n sliver).
   Reweighting cannot buy capacity. Signal has to come from **prior families the model covers
   poorly**, or from real data, not from reweighting inside the prior the model was trained on.
3. **Any reweighting changes the target prior.** At convergence, a tilted model is Bayes-optimal
   for π_w, which is worse on π. It helps only (a) under a capacity bottleneck or (b) if π_w is
   closer to the test distribution. The paper must say which one it claims. §6 claims (b):
   families chosen by real-data regret.
4. **Dataset-level SNIS is weak.**
   - It needs large B to matter at a meaningful ESS.
   - Importance weights fade in over-parameterized nets (Byrd & Lipton).
   - DRO buys the tail, not the mean (TR-MAML, Group-DRO, DR-MAML).
   - So **evaluate tail metrics**. Tilting over **families** rather than individual datasets gives
     a lower-variance signal.
5. **Hardness vs diversity.** APT attributes its gain to diversity, and Arnold et al. find
   uniform-over-difficulty beats hard mining. Hardness as the target is therefore an open
   hypothesis that needs a control arm (§6).
6. **The decoupled-icl result is close to built-in.** Signal CRPS and I(D) both scale with signal
   variance. See §4.7 for the full analysis.

### 4.7 The decoupled-icl branch (aleatoric/epistemic split): how it fits

**What it is.** A port of Decoupled PFNs ([arXiv:2605.06413](https://arxiv.org/abs/2605.06413))
to TabICL regression, pretraining only:
- privileged noiseless labels f_τ, from noise-Monte-Carlo (MC) over the MLP-SCM at fixed causes
  (M=16–32 draws);
- a signal head Q^f and a per-dataset noise head Q^ν, both monotone quantile heads, convolved in
  sample space into the observation predictive;
- a 3-term CRPS loss (observation + λ_f·signal + λ_ν·noise);
- a **signal regret** reward gˢ = CRPS(Q^f, f_τ) − 0 driving the tilt and REINFORCE on φ.

Theory is in `docs/theory/2026-06-20-decoupled-regret-theory.tex` and `-pfn-regret.tex`. The spec is
`docs/design/2026-06-20-decoupled-icl-design.md` (recovered from git history).

**What is sound.**
- *Prop. "filter"* is correct: with the oracle reference and calibrated noise, the expected
  observation regret is the signal regret passed through the noise's |φ_ν|² low-pass filter, and is
  ≤ gˢ. This is a clean, formal account of why regret measured on noisy y is attenuated on noisy
  datasets.
- *Prop. "non-identifiability"* comes from the Decoupled-PFN paper and is correct.

**What is wrong.**
1. **"Exact anti-collapse" does not hold at finite context.**
   - The proposition claims "gˢ_θ = 0 iff F^s_θ = G^s_0", and that "a converged model attains
     it". But with parents observed, G^s_0 = δ_{f_ψ}: the oracle knows ψ.
   - A model that sees only D_train, *even the Bayes-optimal PFN*, predicts the **posterior** of
     f_ψ(x) given D_train, which has epistemic spread.
   - So gˢ_Bayes = E[CRPS(posterior_f, f_ψ)] > 0. It grows with noise σ and function complexity and
     shrinks with n.
   - Even for a constant signal c, the posterior over c has width about σ/√n, so gˢ ∝ σ/√n.
     **Noise leaks back in through the epistemic term.**
   - Signal regret is therefore *Bayes epistemic risk + model excess*, not regret against an
     achievable floor. The tilt up-weights datasets that are hard **even for a Bayes-optimal
     learner** (complex f, small n, high σ). That is the §4.2 problem again, now at the epistemic
     level.
   - The "(proof)" line "the loss-minimizing signal predictive is that marginal, so at convergence
     F^s_θ = G^s_0" conflates the prior-averaged minimizer with the oracle point mass.
2. **MC label noise.** f̂_τ is a mean over M draws, so it carries noise of variance about Var_ε/M.
   CRPS(Q^f, f̂_τ) is biased upward in proportion to the noise level. This is a second aleatoric
   leak (M=16 in the gate script).
3. **The evidence is not interpretable.** The branch has the F5 log_std bug
   (`learnable_hp_prior.py:76,145` on decoupled-icl) and no HP diversity. The model was tiny and
   ran for about 30 steps. "Weighted I(D) > unweighted" is close to guaranteed, since both scale
   with signal variance. There was no control arm and no downstream eval.
4. **Scope conflict with the new story.** It needs f_τ, which exists only for generators we own.
   It cannot drive real-data post-training (§6.2) or an eval on real data.

**What we salvage, ranked.**
- **(S1) Denoised competitor regret: adopt it in Phase 3.**
  - On every synthetic family we own, score **both** the model and the reference against f_τ
    instead of y:
    g = ℓ(μ_θ(x), f_τ) − ℓ(μ_ref(x), f_τ) on the cross-fitted score rows. The point form uses the
    predictive mean or median with squared or absolute error, so no decoupled head is needed.
  - This keeps an **achievable floor**: the reference also only sees D_train, which fixes flaw 1.
  - It removes the aleatoric term from *both* scores, which cuts the variance of g sharply. That
    variance, "exponentiating noise", was a §4.2 problem. The filter proposition explains why the
    result is a stronger signal than observation regret.
  - **Design requirement:** every Phase-3 generator family must emit f_τ, ideally analytically
    rather than by MC, to avoid flaw 2.
- **(S2) An anti-collapse diagnostic for the paper.** Use f_τ and the injected noise to measure the
  **aleatoric share** (noise fraction) and I(D) of tilted vs uniform batches, per family. This is
  how we *empirically prove* the claim that the regret tilt does not concentrate on noise, the claim
  §3 D2 marks as unproven.
- **(S3) The decoupled heads themselves are out of the main paper.** An epistemic/aleatoric split
  for TabICL regression is the Decoupled-PFN contribution (their gains are in BO/HPO/active
  learning). Porting it with CRPS quantile heads is incremental. Park it as a possible separate
  short paper or appendix.

**Branch disposition.**
- Do not merge decoupled-icl.
- In Phase 3, port only `privileged_labels.py` (the adapter), the `f_signal` field on
  `SyntheticBatch`, and `informativeness.py`, with a fix for flaw 2: larger M, or analytic f where
  possible.
- Correct the theory note's anti-collapse proposition to "gˢ ≥ gˢ_Bayes > 0; equality with the
  oracle only as n→∞".

## 5. Literature (details in the companion doc)

- **Already covered:**
  - regret as the adversary's reward (PAIRED);
  - a bandit over task families (Graves et al.);
  - adversarial prior training for TFMs (APT: loss ascent with resets, gains credited to diversity);
  - real-data post-training (Real-TabPFN and -2.5: lr 3e-7, L2-SP, fresh dataset per step);
  - static family mixtures (Mitra);
  - fixed curricula with stress families (O'Prior);
  - a coverage diagnostic (Structural Coverage).
- **Open:** a *regret-driven adaptive* family mixture for TFMs with a KL/ESS trust region, shown to
  beat static mixtures and fixed curricula on a v2-class model. Also *targeted* (tilted) real-data
  post-training.
- **Metrics:** DRO-style methods should be judged on the tail (CVaR over tasks) and the worst
  regime, with the mean as a no-regression check.

## 6. Repositioned method (Phase 3, recorded now, planned later)

### 6.1 Headline: regret-driven adaptive mixture over prior families

- **Families k=1..K.** MLP-SCM and Tree-SCM (existing, now with HP diversity per F6), plus new
  generators targeting the regimes where real-data regret is positive:
  - temporal/drift SCM;
  - grouped / random-effect SCM;
  - covariate-shift queries;
  - latent confounding (O'Prior-style).

  The families are designed with Structural-Coverage descriptors and our real-data regret panels
  (*coverage gap ∧ regret region*).
- **Per-family reward.**
  - ḡ_k is an EMA of **cross-fitted** regret against the reference, averaged over that family's
    datasets and **valid** datasets only (F7).
  - The reference is CatBoost, with a TabPFN variant; ensembling matches the model's (F18).
  - On synthetic families, compute the regret against the **noiseless signal f_τ**, not the noisy
    y: the "denoised competitor regret" (§4.7 S1).
  - Every family generator must therefore emit f_τ.
  - Ablation: observation-level vs denoised regret.
- **Anti-collapse evidence:** log the aleatoric share and I(D) of tilted vs uniform batches, per
  family (§4.7 S2).
- **Mixture.**
  - π_k ∝ π⁰_k · exp(β ḡ_k), with β chosen by the ESS/KL budget over families. This is a
    KL-regularized, Exp3-like bandit with a regret reward.
  - Datasets are sampled from the mixture: resampling, not loss weighting.
  - π⁰ is uniform or Mitra-style.
- **Training.** `init=released`, `adversary=reshape_family` in the unified scheme (F0).
  Continued pretraining of the **released TabICL v2** (feasible on a T4/H100), using
  the Real-TabPFN-style recipe that passed G2.
- **Arms, at matched compute and data budget:**
  1. released v2, no training;
  2. continued pretraining on the original prior only;
  3. uniform mixture over families;
  4. fixed Mitra-style weights;
  5. fixed O'Prior-style LOW→HARD schedule;
  6. **regret-tilted mixture (ours)**;
  7. a permuted-reward control: same ESS trajectory, random family targeting. This separates
     *targeting* from *diversity*;
  8. a learning-progress bandit (Graves-style);
  9. optionally, uniform-over-difficulty (Arnold-style).

### 6.2 Post-training variant: targeted real-data continued training

- Real-TabPFN recipe on TabICL v2 regression, using the OpenML dev pool.
- Cross-fitted regret tilt vs uniform, with a permuted-weights control.
- Tilt at the family/source level as well as the dataset level.

### 6.2b Future direction: APT-style trainable SCM adversary (not scheduled)

Make the generator itself trainable, a neural or SCM-weight adversary as in APT (Wu & Bergman 2025),
updated by pathwise gradient ascent through the generated data. F0's `pathwise` adversary contract
already admits it. What it additionally needs:
- **A differentiable reward.** GBDT regret has no gradient with respect to generator weights. The
  candidates: regret against a frozen released θ₀, regret against a closed-form ridge/GP fitted on the
  context, or the denoised signal regret (§4.7 S1).
- **A trust region in weight or data space**, since the KL between neural generators is
  intractable. The candidates: L2 to the initial weights, MMD against the base prior, or APT-style
  resets.
- **A fix for the weak pathwise signal** under feature standardization.

Research question: does a *regret*-driven trainable adversary avoid APT's need for resets? That is
our anti-collapse argument, made testable. Arms: APT (raw loss + resets) vs regret-pathwise (no
resets) vs regret-pathwise + resets, with the aleatoric-share diagnostic (§4.7 S2).

### 6.3 Evaluation protocol (applies to Phase 2 and all later phases)

- **Tasks:** all BeyondArena regression tasks, IID and non-IID (temporal, grouped) and large-n,
  with all folds. Target ≥ 40 tasks × 5 folds. Assert that dev and eval are disjoint (F19).
- **Seeds:** at least 5 training seeds per arm, sharing the data stream where possible (F14).
- **Primary metric:** per-task log(CRPS_arm / CRPS_released), averaged over folds and seeds.
- **Reported alongside:**
  - the mean;
  - the **CVaR₀.₂ over tasks** (the worst 20%);
  - the **worst regime** (the non-IID slice);
  - the pre-registered **tilted-slice** mean (F17);
  - the win rate against the released model and against the reference.
- **Statistics:** SE clustered by task, or a task×seed mixed model; report the seed SD and the
  minimum detectable effect. The target minimum detectable effect is about 2% relative CRPS.
- **Success criterion for the paper:**
  - arm 6 beats arms 3–5 on CVaR₀.₂ or the worst regime by at least 2 task-level SE;
  - arm 6 is not worse on the mean by more than 1 SE;
  - arm 6 beats arm 7. Beating the permuted-reward control is what shows the regret targeting
    matters, not just the extra diversity.

## 7. Phase 2: noise floor and gates (after Phase 1)

1. Run G1 and G2 (§3 exit criteria).
2. **Noise floor:** 3–5 seeds of the uniform arm under the §6.3 protocol, to measure the seed SD
   and the minimum detectable effect before any method comparison.
3. **Re-run the regret diagnostic** on the fixed prior (F6) and on real data:
   - Is there a positive-regret region on the diverse synthetic prior?
   - Which real regimes are positive?

   This decides the family list for §6.1.

## 8. Open questions for the user

1. **Reference for Phase 3 regret:** CatBoost (cheap, the paper's framing) or TabPFN (stronger, on
   Kaggle)? Proposal: CatBoost as the primary reference, TabPFN as a robustness check.
2. **Upstream TabICL v2 prior:** does the vendored `DEFAULT_SAMPLED_HP` match the prior v2 was
   actually trained on? This matters for F6 and for the claim that the released model "covers" it.
3. **Compute:** measured 2026-09-24 on the local RTX 3050 Ti. Full fine-tuning of released v2,
   bf16 autocast, forward + backward + AdamW:

   | Datasets (B) | Rows (T) | Features (H) | Peak memory |
   |---|---|---|---|
   | 1 | 256 | 20 | 0.56 GiB |
   | 1 | 1024 | 20 | 1.29 GiB |
   | 1 | 2048 | 20 | 2.11 GiB |
   | 1 | 1024 | 50 | 2.06 GiB |
   | 2 | 1024 | 20 | 2.19 GiB |
   | 4 | 256 | 20 | 1.57 GiB |

   - The model has 28.5M parameters, so memory scales with B·T·H, roughly linearly in B because
     the grouped model runs a per-dataset forward.
   - **A 24 GB GPU (RTX 4090 / L4 / A10G) is enough for everything planned.** Per-step regret is
     computed under no_grad, so SNIS or resampling works with gradient accumulation at any B.
   - 48 GB (L40S / A6000) is only needed for B≥16 at T≥1k and H≥50 without accumulation, or for
     long contexts (≥8k rows) plus a pathwise adversary. An H100 buys throughput, not feasibility.
   - **The likely bottleneck is the CPU, not the GPU:** CatBoost reference fits and SCM generation
     are CPU-bound. Rent 16–32 vCPUs and ≥64 GB RAM with the GPU.
   - Re-measure throughput (steps/s including reference fits) in the G2 run before sizing the
     Phase-3 matrix (9 arms × 5 seeds).
4. **Paper scope:** keep φ-reshaping over continuous HPs as a secondary ablation, or drop it in
   favour of the family-level tilt? Proposal: keep it as an ablation behind F5–F7 and F10–F12.
5. **Decoupled heads (§4.7 S3):** park them entirely, or keep them as an appendix / second paper?
   Proposal: park. Only the privileged labels (S1, S2) enter the main story.
