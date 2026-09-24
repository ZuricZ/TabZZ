# Decoupled ICL for TabZZ — Design Spec

**Date:** 2026-06-20
**Status:** Approved (brainstorming) — pending implementation plan
**Supersedes (conceptually):** the Bayes-floor / aleatoric-oracle note (2026-06-18 discussion)
**Design source:** `docs/theory/2026-06-20-decoupled-pfn-regret.tex`, `docs/theory/2026-06-20-decoupled-regret-theory.tex`, `docs/research/tabicl-architecture-notes.md`
**Reference:** Decoupled PFNs (arXiv:2605.06413) — no public code repo located; architecture taken from the design note.

---

## 1. Problem & principle

D1's adversarial reward is currently `excess = ℓ_θ(y) − ℓ★_GBDT`. On the **synthetic SCM prior** this collapses to ~0: the model owns its own prior, so it beats the GBDT everywhere and the adversary gets no gradient (recorded in `no-tilted-region-on-synthetic-prior`). The failsafe (Remark 2) also conflates two cases — "pure noise" and "noisy-but-learnable" — both reading as `g≈0`.

**Decoupled ICL** fixes this by exploiting the fact that we *own the generator*. The generator emits the privileged per-row label `f_τ` — the noiseless signal — from which the realized noise `ε* = y − f_τ` follows. D1's reward becomes **signal regret**: the model's strictly-proper score of its **signal head** against the noiseless `f_τ`. The aleatoric floor is removed *by construction* (we score against `f_τ`, not `y`), so no GBDT and no observation-floor estimate are needed on the synthetic prior.

This is **identifiable** only because of the privileged labels: Proposition 1 of the note shows the epistemic/aleatoric split is *not* recoverable from the observation predictive alone.

### 1a. Why signal regret beats observation regret (the theory, from `2026-06-20-decoupled-regret-theory.tex`)

Two results make this more than a heuristic and pin down what must be implemented:

- **Filter bridge (Prop. "filter").** With the oracle reference and calibrated noise, the observation regret the adversary currently sees is the signal regret passed through a noise low-pass filter:
  `0 ≤ E[g_θ | D_train, x_test] = d²_C(F_θ, G_0) = (1/2π)∫|Δ̂ˢ(ω)|²·|φ̂_ν(ω)|² dω ≤ d²_C(Fˢ_θ, Gˢ_0) = gˢ_θ`.
  For Gaussian noise `|φ̂_ν|² = e^{−σ²ω²}` — the model's signal error gets its informative high frequencies multiplied to ~0 exactly where noise is large. **Signal regret `gˢ_θ` is the unattenuated object**, carrying gradient where observation regret has lost it. This is the formal reason the synthetic-prior collapse happens and why scoring on the signal channel fixes it.
- **Exact anti-collapse (Prop. "anticollapse").** `gˢ_θ = d²_C(Fˢ_θ, Gˢ_0) ≥ 0`, with equality **iff** the model matches the true signal law (strict propriety of CRPS). If the signal is constant in `x` (the formal meaning of "no learnable signal"), a converged model attains `gˢ_θ = 0` → `e^{β·gˢ} = 1` → **no excess tilt mass, exactly, at any context length.** "Unlearnable" and "already learned" are told apart by one scalar. This is *why* no hard gate is needed (§7) — it replaces the hand-wave with a proof.

**Exactness caveat (parents observed).** Both results are exact when the oracle signal law is a point mass `Gˢ_0 = δ_{f_ψ}`, i.e. **X contains all parents** — true for Tree-SCM (always non-causal) and MLP-SCM non-causal mode. In MLP-SCM **causal mode**, `Gˢ_0` carries irreducible cause-identification spread (floor `∫Gˢ_0(1−Gˢ_0) > 0`), so scoring `CRPS(q^f, f_ψ)` against the single realized `f_ψ` with `ℓ★ = 0` is **positively biased** by that entropy and anti-collapse is approximate there. See §7 for the accepted-bias decision and the `I(D)` tripwire.

## 2. Scope boundary (read this first)

- **In scope — pretraining only.** This branch changes the *from-scratch pretraining* path: `LearnableHPPrior` + `AlternatingScheme`, on the synthetic SCM prior where `f_τ` is computable.
- **Out of scope — post-training is unchanged.** `RoundBasedScheme` + `RegretBaseline` (CatBoost) on real/OOD data stays exactly as-is. On real data there is no generator, so no `f_τ`, so the decoupling cannot run; CatBoost remains the correct external floor there (the model genuinely loses to GBDTs off-distribution — that's where the tilted region lives). The decoupling *replaces* CatBoost for synthetic-prior regret; it does not touch the real-data path.
- **No informativeness gate in the core** (see §7). Kept as a logged diagnostic only.

## 3. Architecture decisions (locked during brainstorming)

| Decision | Choice | Rationale |
|---|---|---|
| Build scope | **Full decoupled PFN** | Two heads + convolution + 3-term loss + signal regret, in one branch. |
| Latent-head realization | **Quantile + CRPS (sample-space)** | Reuses D2's monotone quantile head; convolution is free in sample space; no Gaussian assumption; strictly proper → D1×D2 composes via the `ScoringRule` seam. (Binned-categorical convolution rejected: assumes Gaussian terminal noise, bypasses the existing CRPS seam.) |
| Privileged-label method | **Noise-MC, M=32 → `f_τ` only** | Fix causes + mechanism, redraw injected noise M times, regenerate the y-node; per-row mean = `f_τ` (exact). The **realized noise is derived**: `ε*_i = y_i − f_τ(x_i)` (a point label, no extra MC). `σ²_τ` is no longer a *training* label (the noise head learns the full law from `ε*`); keep it as an optional logged diagnostic. `M` is a knob; noiseless `std=0` pass is first-order-biased under multi-layer injection, so MC mean is used for `f_τ`. |
| Gate | **Diagnostic only** | Exact anti-collapse (§1a Prop) self-excludes noise/constant-signal datasets; a hard gate would fight the note's causal-mode argument. |
| Causal mode (`ℓ★`) | **Both modes, `ℓ★ = 0`, accept causal bias** | Generate causal + non-causal; score `CRPS(q^f, f_ψ)` with `ℓ★ = 0` everywhere. Exact for non-causal (Tree-SCM + non-causal MLP); positively biased on causal MLP by the cause-identification entropy. The note treats causal spread as desirable epistemic structure; the `I(D)` diagnostic is the tripwire if the tilt parks on low-signal-R² (unobserved-cause) datasets. Rao-Blackwell floor deferred. |
| Noise head | **Per-dataset monotone quantile head `Q^ν` (CRPS-scored)** | A *second* `MonotoneQuantileHead`, not a scalar `log σ̂²`. Supervised by `CRPS(ν_θ, ε*)` against the realized noise — **no log-variance regression**; everything is one proper rule (CRPS) across all three channels. Default conditioning is **per-dataset** `Q^ν(u\|D)` (matches the SCM's one-noise-scale-per-dataset draw); per-query `Q^ν(u\|x,D)` is the more expressive option, scalar-Gaussian `N(0,σ̂²)` the cheap ablation. The CRPS noise term drives `ν_θ → ν_ψ`, which is what makes the filter bridge's "calibrated noise" hold (§1a Remark). |

### 3a. Default hyperparameters (from arXiv:2605.06413, Appendix B.3)

| Param | Value | Notes |
|---|---|---|
| `λ_y` (observation) | `1.0` | |
| `λ_f` (signal) | `1.0` | |
| `λ_ν` (noise) | `0.1` | Paper's `λ_σ=0.1` weighted a **log-variance MSE**; ours weights a **CRPS** noise term (different units), so `0.1` is an inherited *starting point* to tune, not a like-for-like transfer. |
| MC samples `M` (privileged `f_τ`) | `32` | Our knob (not a paper value). |
| CRPS sample count for convolution | `M_y ~ 64` | Energy-estimator samples for `q^y`; tune for variance/cost. |
| Head LR / backbone LR | `3e-4` / `1e-5` | **Reference only** — paper *fine-tunes a pretrained checkpoint*. Our from-scratch tiny runs likely need a single higher LR (current L3 uses `1e-3`); treat the split as guidance for the eventual full-scale fine-tune, not binding for local. |
| Weight decay / grad-clip / batch | `1e-5` / `5.0` / `32` | Same regime caveat as LRs. |
| Scheduler | warmup + cosine | |

## 4. Components

| Component | File | Role |
|---|---|---|
| Privileged-label extractor | `src/tabzz/adapters/privileged_labels.py` *(new)* | Given a sampled SCM mechanism + causes, compute `f_τ` per row by **noise-MC** (M=32): redraw every `GaussianNoise` injection at fixed causes, regenerate the y-node, take the per-row mean. The realized noise `ε* = y − f_τ` is derived downstream (not extracted here). Optional `σ²_τ` (per-row var) for diagnostics only. Runtime `std` toggling + re-draws only — **no `third_party/` edits**. Adapter seam (only place that imports tabicl SCM internals). |
| Label-carrying batch | `src/tabzz/interfaces/dataset.py` | Add optional `f_signal: Tensor \| None` (B,T) to `SyntheticBatch`, aligned with `(X, y)`. The noise label is `eps = y − f_signal` (derived, not stored). `None` for classification / non-privileged priors (backward compatible). |
| Label emission | `src/tabzz/adapters/scm_factory.py` | `generate_scm_dataset(..., privileged=True)` returns the `f_signal` channel. Must come from the *same* mechanism that produced `(X,y)`, so emitted at generation (not a post-hoc wrapper). |
| Two heads | `src/tabzz/adapters/tabicl_head.py`, `tabicl_model.py` | **signal head** `Q^f` and **noise head** `Q^ν` — *two* `MonotoneQuantileHead`s off the `icl_predictor` representation (extends `install_monotone_head` to install both). `Q^f` is a law over the noiseless signal; `Q^ν` is a law over the additive noise (per-dataset conditioning by default). No scalar/log-variance head. |
| Convolution / observation predictive | `losses/decoupled.py` or `tabicl_model.py` | Sample-space: `y⁽ᵐ⁾ = Q^f(U⁽ᵐ⁾) + Q^ν(V⁽ᵐ⁾)`, `U,V ~ Unif(0,1)` iid. Both quantile maps are differentiable in θ → pathwise low-variance gradients, no Φ-matrix, no grid. Existing single observation head recovered as `ν_θ → δ`. |
| Decoupled loss | `src/tabzz/losses/decoupled.py` *(new)* | `L = CRPS(q^y, y) + λ_f·CRPS(Q^f, f_τ) + λ_ν·CRPS(Q^ν, ε*)`, all three via the **same** sample/energy CRPS estimator against point labels, returned **(B,) unreduced**. Caller reduces (mean in `train_step`, SNIS sum in `reweight`). |
| Signal-regret reward | `src/tabzz/priors/baselines.py` (`SignalRegretBaseline`, new) + `losses/signal_crps.py` (new) | **`TiltedPrior` is untouched** — signal mode is pure configuration. Construct `TiltedPrior(loss_fn=SignalCRPS, baseline=SignalRegretBaseline)`: `SignalCRPS` scores the model's **signal head** `Q^f` against `batch.f_signal` (so `TiltedPrior`'s internal `ℓ_θ = mean_test CRPS(Q^f, f_τ)`); `SignalRegretBaseline` returns the signal floor (`= 0` under the accepted-bias decision, `requires_proper_loss=True`) → `excess = signal regret`. `AlternatingScheme.loss_fn` stays the separate 3-term decoupled loss (θ-step). |
| Informativeness diagnostic | `src/tabzz/priors/tilt.py` (logging) | `I(D) = Var_x(E[f|x]) / Var_x(f)` via a cheap RF R² on the privileged `f_τ` channel. **Logged, not gated.** |

## 5. Two-head wiring (against TabICL internals)

Per `docs/research/tabicl-architecture-notes.md`, TabICL Stage 3 `ICLearning` (`_model/learning.py`) produces per-test-row representations, decoded to quantiles by `icl_predictor.decoder` (`_model/quantile_dist.py`, `QuantileToDistribution`). TabZZ already swaps this decoder via `install_monotone_head` (`adapters/tabicl_head.py:26`: `module.icl_predictor.decoder = MonotoneQuantileHead(...)`).

Decoupled extension (all in `adapters/`): install **two** `MonotoneQuantileHead`s on `icl_predictor`, replacing the single decoder.
- **Signal head** `Q^f` = `MonotoneQuantileHead` over the per-query `icl_predictor` representation → law over the *noiseless* signal.
- **Noise head** `Q^ν` = a second `MonotoneQuantileHead` → law over the additive noise. Default conditioning is **per-dataset** (read a pooled/aggregate representation, not per-query), matching the SCM's one-noise-scale-per-dataset draw; per-query is the more expressive variant. No scalar/log-variance head.
- **Observation predictive** = sample-space convolution `y⁽ᵐ⁾ = Q^f(U) + Q^ν(V)` (no module change to `third_party/`).
- **`forward_train` returns a structured output** carrying both `Q^f` and `Q^ν` (e.g. a small dataclass / namedtuple), so the same forward feeds both the 3-term decoupled loss (θ-step) and `SignalCRPS` (tilt). Back-compat: classification / single-head callers still get the plain tensor.

## 6. Data flow (one AlternatingScheme step)

1. `LearnableHPPrior.sample` → `generate_scm_dataset(privileged=True)` → batch carries `(X, y, d, f_signal)`; derive `ε* = y − f_signal`.
2. **θ-step:** `forward_train` → `(Q^f, Q^ν)`; sample `f⁽ᵐ⁾, ε⁽ᵐ⁾`, form `y⁽ᵐ⁾ = f⁽ᵐ⁾ + ε⁽ᵐ⁾`; 3-term decoupled loss `CRPS(q^y,y) + λ_f CRPS(Q^f,f_τ) + λ_ν CRPS(Q^ν,ε*)`; backward; AdamW on `model.trainable_parameters()`.
3. **φ-step** (every `refresh_n`): signal regret `g(D) = mean_test CRPS(Q^f, f_τ)` per dataset; `weights = softmax(β·g)` (ESS-targeted β); REINFORCE on φ. Log `I(D)`, `excess`, `ess_frac`.

**φ-consistency constraint (v1).** The φ-step reuses `TiltedPrior`'s cached signal-regret `excess` **only when `stop_grad=True`** (the default). `AlternatingScheme`'s `stop_grad=False` two-timescale branch and the reparam pathwise branch (`scheme.py:155, 201`) recompute excess via `AlternatingScheme.loss_fn` — which is the 3-term decoupled loss, **not** `SignalCRPS` — and would mis-score the regret. So **v1 requires `stop_grad=True` + REINFORCE**. Signal-regret under reparam/two-timescale needs a separate `tilt_loss_fn` on `AlternatingScheme`; deferred (consistent with reparam Phase B already being out of scope, §10). This keeps `TiltedPrior` *and* `AlternatingScheme` untouched for v1.

## 7. Why no gate (decision record)

The gate `I(D) > η` targeted "genuinely no signal" datasets. The exact anti-collapse proposition (§1a) makes it redundant in the parents-observed regime:
- **Noise datasets:** scored against `f_τ` not `y` → noise no longer inflates regret. Handled by construction.
- **Saturated / constant `f_τ`:** signal constant in `x` → a converged model attains `gˢ_θ = 0` *exactly* (Prop., strict propriety) → `e^{β·gˢ} = 1` → no excess mass, at any context length. Not a hand-wave: one scalar separates "unlearnable" from "already learned".
- **Causal-mode epistemic spread:** the note explicitly wants this *rewarded* ("structure D1 should hunt"); a gate would wrongly exclude it.

So the gate is removed from the core. `I(D) = Var_x(E[f|x])/Var_x(f)` is **logged** (cheap RF R² on the `f_τ` channel) as the tripwire for the one approximate case — causal-mode `ℓ★=0` bias (§3): causal/unobserved-cause datasets have **low** `I(D)`, so if the tilt concentrates there, that's the bias parking and we re-introduce the gate (or the Rao-Blackwell floor) then.

## 8. Invariants honored

- Only `adapters/` imports tabicl (`privileged_labels.py`, `tabicl_model.py`, `tabicl_head.py`).
- `Loss.__call__` returns `(B,)` unreduced — every term of the decoupled loss and the signal regret return per-dataset vectors.
- `train_sizes.min()` split everywhere.
- `S = CRPS` strictly proper → D1×D2 composes via the shared `ScoringRule` protocol; the ordinal-CE fallback is *not* used here.
- No `third_party/` edits (runtime `GaussianNoise.std` toggle + noise re-draws only).

## 9. Testing & success criterion

**Unit**
- Privileged labels: MC `f_τ` mean is stable across seeds; on a 1-layer SCM the derived `ε* = y − f_τ` matches the injected-noise draw within tolerance; noiseless pass ≈ MC mean only when single-layer (documents the bias). Optional `σ²_τ` diagnostic matches analytic injected variance.
- Convolution: sample-space `q^y` CRPS matches the closed form when `Q^f`, `Q^ν` are Gaussian.
- Decoupled loss: returns `(B,)`, no internal `.mean()`; each of the three CRPS terms independently shaped `(B,)`.
- Two-head forward: `Q^f`, `Q^ν`, `q^y` shapes correct; non-crossing preserved on **both** quantile heads.
- Noise head: `CRPS(Q^ν, ε*)` minimizer recovers the injected noise law (e.g. a per-dataset Gaussian width) on a controlled SCM.

**Integration (the payoff)**
- On the synthetic prior, signal regret yields **non-degenerate SNIS weights** (`excess > 0`, `ESS < 1`) where GBDT regret gave `excess = 0 / ESS = 1`. This is the headline this branch exists to produce.
- **No-regression panel** (from the tex §8): observation-CRPS on a uniform-prior holdout and on the easy-bulk datasets (where the checkpoint already wins) does **not** regress while the adversary targets the epistemically-hard minority. Guards the deployed `q^y` against the decoupling hurting the bulk.
- `I(D)` logged and finite; pure-noise datasets show low `g` without a gate.

**Success criterion:** a from-scratch `AlternatingScheme` run on the synthetic prior shows sustained `excess > 0` and `ESS < 1` from signal regret, with all three CRPS channels (observation / signal / noise) decreasing stably, and the no-regression panel flat-to-better. The L3 ablation (`experiments/local/l3_saddle_gate.py`) gains a "signal-regret D1" cell to compare against the (degenerate) GBDT-regret D1 cell.

## 10. Out of scope

- Post-training / real-data path (keeps CatBoost `RegretBaseline`).
- Hard informativeness gate (diagnostic only; add later if needed).
- Rao-Blackwell causal signal floor (causal MLP uses `ℓ★=0` with accepted bias, §3).
- Per-query heteroscedastic noise head and scalar-Gaussian ablation are *variants* of the per-dataset default, not separate work — but only the per-dataset default is required for v1.
- Reparam Phase B wiring beyond what already exists (privileged `f_signal` must flow through both REINFORCE and reparam, but the existing reparam plumbing is reused, not redesigned).
- TabPFN (`BARDistribution`) — TabICL only.
