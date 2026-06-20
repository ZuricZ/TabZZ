# Decoupled ICL for TabZZ — Design Spec

**Date:** 2026-06-20
**Status:** Approved (brainstorming) — pending implementation plan
**Supersedes (conceptually):** the Bayes-floor / aleatoric-oracle note (2026-06-18 discussion)
**Design source:** `.docs/2026-06-20-decoupled-pfn-regret.tex`, `.docs/tab_pfn_icl_arch.md`
**Reference:** Decoupled PFNs (arXiv:2605.06413) — no public code repo located; architecture taken from the design note.

---

## 1. Problem & principle

D1's adversarial reward is currently `excess = ℓ_θ(y) − ℓ★_GBDT`. On the **synthetic SCM prior** this collapses to ~0: the model owns its own prior, so it beats the GBDT everywhere and the adversary gets no gradient (recorded in `no-tilted-region-on-synthetic-prior`). The failsafe (Remark 2) also conflates two cases — "pure noise" and "noisy-but-learnable" — both reading as `g≈0`.

**Decoupled ICL** fixes this by exploiting the fact that we *own the generator*. The generator emits privileged per-row labels `(f_τ, σ²_τ)` — the noiseless signal and the aleatoric variance. D1's reward becomes **signal regret**: the model's strictly-proper score of its **latent-signal head** against the noiseless `f_τ`. The aleatoric floor is removed *by construction* (we score against `f_τ`, not `y`), so no GBDT and no observation-floor estimate are needed on the synthetic prior.

This is **identifiable** only because of the privileged labels: Proposition 1 of the note shows the epistemic/aleatoric split is *not* recoverable from the observation predictive alone.

## 2. Scope boundary (read this first)

- **In scope — pretraining only.** This branch changes the *from-scratch pretraining* path: `LearnableHPPrior` + `AlternatingScheme`, on the synthetic SCM prior where `(f_τ, σ²_τ)` are computable.
- **Out of scope — post-training is unchanged.** `RoundBasedScheme` + `RegretBaseline` (CatBoost) on real/OOD data stays exactly as-is. On real data there is no generator, so no `f_τ`, so the decoupling cannot run; CatBoost remains the correct external floor there (the model genuinely loses to GBDTs off-distribution — that's where the tilted region lives). The decoupling *replaces* CatBoost for synthetic-prior regret; it does not touch the real-data path.
- **No informativeness gate in the core** (see §7). Kept as a logged diagnostic only.

## 3. Architecture decisions (locked during brainstorming)

| Decision | Choice | Rationale |
|---|---|---|
| Build scope | **Full decoupled PFN** | Two heads + convolution + 3-term loss + signal regret, in one branch. |
| Latent-head realization | **Quantile + CRPS (sample-space)** | Reuses D2's monotone quantile head; convolution is free in sample space; no Gaussian assumption; strictly proper → D1×D2 composes via the `ScoringRule` seam. (Binned-categorical convolution rejected: assumes Gaussian terminal noise, bypasses the existing CRPS seam.) |
| Privileged-label method | **Noise-MC, M=32 (both labels)** | Fix causes + mechanism, redraw injected noise M times, regenerate the y-node; per-row mean = `f_τ` (exact), per-row var = `σ²_τ` (exact). Cost ≈ M SCM forwards/dataset, vectorized over rows. `M` is a knob. Noiseless `std=0` pass is first-order-biased under multi-layer injection, so MC is used for `f_τ` too. |
| Gate | **Diagnostic only** | The decomposition self-excludes noise/constant-signal datasets; a hard gate would fight the note's causal-mode argument. |

## 4. Components

| Component | File | Role |
|---|---|---|
| Privileged-label extractor | `src/tabzz/adapters/privileged_labels.py` *(new)* | Given a sampled SCM mechanism + causes, compute `(f_τ, σ²_τ)` per row by **noise-MC** (M=32): redraw every `GaussianNoise` injection at fixed causes, regenerate the y-node, take per-row mean/var. Runtime `std` toggling + re-draws only — **no `third_party/` edits**. Adapter seam (only place that imports tabicl SCM internals). |
| Label-carrying batch | `src/tabzz/interfaces/dataset.py` | Add optional `f_signal: Tensor \| None` (B,T) and `sigma2: Tensor \| None` (B,T) to `SyntheticBatch`, aligned with `(X, y)`. `None` for classification / non-privileged priors (backward compatible). |
| Label emission | `src/tabzz/adapters/scm_factory.py` | `generate_scm_dataset(..., privileged=True)` returns the two extra channels. Labels must come from the *same* mechanism that produced `(X,y)`, so they are emitted at generation (not a post-hoc wrapper). |
| Two heads | `src/tabzz/adapters/tabicl_head.py`, `tabicl_model.py` | **latent-signal head** `q^f` = monotone quantile head on `icl_predictor` representation (extends `install_monotone_head`); **aleatoric head** = small MLP `d_model → log σ̂²` (scalar per query) off the same representation. |
| Convolution / observation predictive | `losses/decoupled.py` or `tabicl_model.py` | Sample-space: draw `f⁽ˢ⁾` from `q^f`, set `y⁽ˢ⁾ = f⁽ˢ⁾ + σ̂·z`, `z~N(0,1)`. Existing single observation head is recovered by marginalizing the two heads. |
| Decoupled loss | `src/tabzz/losses/decoupled.py` *(new)* | `L = CRPS(q^y, y) + λ_f·CRPS(q^f, f_τ) + λ_σ·(log σ̂² − log σ²_τ)²`, returned **(B,) unreduced**. Caller reduces (mean in `train_step`, SNIS sum in `reweight`). |
| Signal-regret reward | `src/tabzz/priors/tilted_prior.py` + `OracleBaseline` | "Signal mode": `ℓ_θ = mean_test CRPS(q^f, f_τ)`, `ℓ★ = 0` (signal floor is structurally zero) → `excess = signal CRPS`. `OracleBaseline → 0` is now *correct*. |
| Informativeness diagnostic | `src/tabzz/priors/tilt.py` (logging) | `I(D) = Var_x(E[f|x]) / Var_x(f)` via a cheap RF R² on the privileged `f_τ` channel. **Logged, not gated.** |

## 5. Two-head wiring (against TabICL internals)

Per `.docs/tab_pfn_icl_arch.md`, TabICL Stage 3 `ICLearning` (`_model/learning.py`) produces per-test-row representations, decoded to quantiles by `icl_predictor.decoder` (`_model/quantile_dist.py`, `QuantileToDistribution`). TabZZ already swaps this decoder via `install_monotone_head` (`adapters/tabicl_head.py:26`: `module.icl_predictor.decoder = MonotoneQuantileHead(...)`).

Decoupled extension (all in `adapters/`):
- **Latent-signal head** = the existing `MonotoneQuantileHead` over the `icl_predictor` representation, reinterpreted as `q^f` (a distribution over the *noiseless* signal).
- **Aleatoric head** = a new small MLP (`d_model → 1`, `log σ̂²`) reading the same `icl_predictor` representation. Installed alongside the decoder.
- **Observation predictive** = sample-space convolution of `q^f` with `N(0, σ̂²)` (no module change to `third_party/`).

## 6. Data flow (one AlternatingScheme step)

1. `LearnableHPPrior.sample` → `generate_scm_dataset(privileged=True)` → batch carries `(X, y, d, f_τ, σ²_τ)`.
2. **θ-step:** `forward_train` → `(q^f, σ̂²)`; build `q^y` by convolution; 3-term decoupled loss; backward; AdamW on `model.trainable_parameters()`.
3. **φ-step** (every `refresh_n`): `g(D) = mean_test CRPS(q^f, f_τ)` per dataset; `weights = softmax(β·g)` (ESS-targeted β); REINFORCE on φ (pathwise under reparam). Log `I(D)`, `excess`, `ess_frac`.

## 7. Why no gate (decision record)

The gate `I(D) > η` targeted "genuinely no signal" datasets. With the decomposition:
- **Noise datasets:** scored against `f_τ` not `y` → noise no longer inflates regret. Handled by construction.
- **Saturated / constant `f_τ`:** model trivially predicts the constant → `g ≈ 0` → self-excluded by the reward itself.
- **Causal-mode epistemic spread:** the note explicitly wants this *rewarded* ("structure D1 should hunt"); a gate would wrongly exclude it.

So the gate is removed from the core. `I(D)` is logged so we can detect empirically if the adversary ever collapses onto a high-entropy-but-unlearnable corner; if it does, re-introduce the gate then.

## 8. Invariants honored

- Only `adapters/` imports tabicl (`privileged_labels.py`, `tabicl_model.py`, `tabicl_head.py`).
- `Loss.__call__` returns `(B,)` unreduced — every term of the decoupled loss and the signal regret return per-dataset vectors.
- `train_sizes.min()` split everywhere.
- `S = CRPS` strictly proper → D1×D2 composes via the shared `ScoringRule` protocol; the ordinal-CE fallback is *not* used here.
- No `third_party/` edits (runtime `GaussianNoise.std` toggle + noise re-draws only).

## 9. Testing & success criterion

**Unit**
- Privileged labels: on a 1-layer SCM with known injected `σ`, MC `σ²_τ` matches the analytic injected variance within tolerance; MC `f_τ` mean is stable across seeds; noiseless pass ≈ MC mean only when single-layer (documents the bias).
- Convolution: sample-space `q^y` CRPS matches the closed form for Gaussian `q^f`.
- Decoupled loss: returns `(B,)`, no internal `.mean()`; each term independently shaped `(B,)`.
- Two-head forward: `q^f`, `σ̂²`, `q^y` shapes correct; non-crossing preserved on `q^f`.

**Integration (the payoff)**
- On the synthetic prior, signal regret yields **non-degenerate SNIS weights** (`excess > 0`, `ESS < 1`) where GBDT regret gave `excess = 0 / ESS = 1`. This is the headline this branch exists to produce.
- `I(D)` logged and finite; pure-noise datasets show low `g` without a gate.

**Success criterion:** a from-scratch `AlternatingScheme` run on the synthetic prior shows sustained `excess > 0` and `ESS < 1` from signal regret, with the decoupled heads training stably (signal-CRPS and noise-MSE both decreasing). The L3 ablation (`experiments/local/l3_saddle_gate.py`) gains a "signal-regret D1" cell to compare against the (degenerate) GBDT-regret D1 cell.

## 10. Out of scope

- Post-training / real-data path (keeps CatBoost `RegretBaseline`).
- Hard informativeness gate (diagnostic only; add later if needed).
- Reparam Phase B wiring beyond what already exists (privileged labels must flow through both REINFORCE and reparam, but the existing reparam plumbing is reused, not redesigned).
- TabPFN (`BARDistribution`) — TabICL only.
