# TabZZ: Regression Upgrades for Tabular Foundation Models — Design Spec

**Date:** 2026-06-04
**Status:** Approved skeleton, pending spec review
**Base model:** TabICL v2 (ICML 2026), vendored fork

---

## 1. Goal

A research repository that holds **two or more independent regression upgrades**
over the current SOTA tabular foundation model (TabICL v2), structured so that
each upgrade is an isolated, composable contribution rather than a tangled patch.

Two initial directions:

1. **Adversarial prior refinement** — reshape the synthetic pretraining prior to
   concentrate sampling mass on datasets where the model underperforms its
   attainable optimum, via importance-tilted priors (DRO → IS → REINFORCE). Full
   theory in `tab_gan_v2.tex`.
2. **Better regression losses** — replace TabICL's quantile head/loss to fix
   quantile crossing, via CRPS and ordinal cross-entropy plus a structurally
   monotone head. TabPFN degrades regression into flat multiclass CE (discards
   ordering); TabICL's quantile head suffers crossing. Both are the target.

The architecture must let a third/fourth direction slot in later without
disturbing these two.

## 2. Constraints

- **Compute:** local RTX 3050 Ti Laptop (4 GB VRAM) for prototyping; cloud
  (RunPod/Lambda H100) to scale full pretraining runs.
- **Local strategy:** continued pretraining from the TabICL v2 checkpoint and
  small-scale from-scratch ablations (reduced `embed_dim`, fewer blocks) — not
  full pretraining from scratch.
- **Evaluation:** synthetic held-out loss for fast iteration + a small fixed real
  benchmark (OpenML-CC18 subset) for periodic validation. TabArena is the
  eventual validation target (later milestone, not initial scope).
- **License:** TabICL is Apache 2.0 — safe to vendor and modify.

## 3. Why TabICL (not TabPFN)

- Full pretraining stack is open (`src/tabicl/prior/`, `scripts/train_stage*.sh`).
  TabPFN v3 weights are non-commercial and its pretraining infra is not public.
- It is the current SOTA — beating it is the stronger claim.
- The three-stage architecture (ColEmbedding → RowInteraction → ICLearning)
  isolates intervention points cleanly: Direction 1 hooks the prior + training
  loop; Direction 2 swaps the output head/loss.
- ~10× faster than TabPFN → more local ablations before cloud.

## 4. Architecture

### 4.1 Strategy: vendored fork + override layer

Vendor TabICL under `third_party/tabicl/` (git subtree, pinned commit), kept
**pristine**. Research code lives in `src/tabzz/`, depending only on a set of
clean interfaces. Vendored internals are reached exclusively through an adapter
layer.

Rationale: the required interventions are deep (private `_model` / `prior`
modules), ruling out a pure "import-and-subclass" dependency approach; but the two
directions must stay isolated and the upstream baseline reproducible, ruling out
fork-in-place editing.

### 4.2 Design patterns applied

| Seam | Pattern | Why |
|---|---|---|
| `Loss`, `Prior` | **Strategy** | Swap losses (D2) / priors (D1) at runtime |
| `TiltedPrior`, IS reweighting | **Decorator** | D1 composes over D2 without touching it |
| `adapters/` | **Adapter** | Isolate vendored TabICL; version bumps break only adapters |
| `registry.py` | **Factory** | Build loss/prior/model from typed config |
| `training/loop.py` | **Facade** | One entry point over the alternating scheme |

### 4.3 Repo layout

```text
TabZZ/
├── third_party/
│   └── tabicl/                      # vendored upstream (git subtree, pinned) — PRISTINE
├── src/tabzz/
│   ├── interfaces/                  # the seams — pure ABCs, no TabICL imports
│   │   ├── prior.py                 # Prior ABC: sample(), log_prob()
│   │   ├── loss.py                  # Loss ABC: per-dataset (unreduced) loss
│   │   └── model.py                 # Model ABC: forward, output-head contract
│   ├── adapters/                    # Adapter: bind vendored TabICL to interfaces
│   │   ├── tabicl_model.py          # wraps _model.tabicl.TabICL
│   │   ├── tabicl_prior.py          # wraps prior._mlp_scm generator
│   │   └── tabicl_head.py           # exposes the regression head as a swap point
│   ├── priors/                      # ── Direction 1 ──
│   │   ├── baselines.py             # ℓ^orc / ℓ^Bayes / progress estimators
│   │   ├── tilt.py                  # SNIS weights, β↔ε control, Donsker–Varadhan
│   │   ├── shaping.py               # REINFORCE + reparam estimators for φ
│   │   └── tilted_prior.py          # Decorator: TiltedPrior(BasePrior)
│   ├── losses/                      # ── Direction 2 ──
│   │   ├── crps.py                  # CRPS (= ∫ pinball dτ)
│   │   ├── ordinal.py               # ordinal CE
│   │   ├── monotone_head.py         # non-crossing quantile head
│   │   └── registry.py              # Factory: name → Loss
│   ├── training/                    # Facade: shared loop, hooks, scheme
│   │   ├── loop.py
│   │   ├── scheme.py                # saddle-point alternation (D1 only)
│   │   └── reweight.py              # IS batch-reweighting hook (Decorator)
│   ├── eval/                        # synthetic + small real bench; TabArena (later)
│   ├── config/                      # dataclass configs (typed, seeded)
│   └── utils/                       # seed, device, checkpoint, shape asserts
├── experiments/                     # one dir per experiment: config + run script
├── tests/
└── docs/                            # specs (this file lives in .docs/)
```

### 4.4 The three seams (load-bearing)

**`interfaces/loss.py` — Strategy.**
```python
class Loss(ABC):
    @abstractmethod
    def __call__(self, output: ModelOutput, target: Tensor) -> Tensor:
        """Per-dataset loss, shape (batch,). NO reduction — caller aggregates."""
```
Returning *unreduced* per-dataset loss is the single decision that makes the two
directions compose: it is exactly the `ℓ_θ(D)` vector the IS reweighting in
Direction 1 consumes.

**`interfaces/prior.py` — Strategy + score hook.**
```python
class Prior(ABC):
    @abstractmethod
    def sample(self, batch_size: int, *, generator: torch.Generator) -> list[Dataset]: ...
    def log_prob(self, dataset: Dataset) -> Tensor:
        """∇_φ log p_φ(D) support. NotImplemented → REINFORCE unavailable."""
```

**`adapters/` — Adapter.** Vendored TabICL is never imported outside `adapters/`.
Research code depends only on `interfaces/`.

### 4.5 Composition matrix

| Run | Prior | Loss |
|---|---|---|
| Baseline (reproduce upstream) | `BasePrior` | `PinballLoss` / `CELoss` |
| Direction 2 only | `BasePrior` | `CRPSLoss` (+ monotone head) |
| Direction 1 only | `TiltedPrior` | baseline loss |
| Both | `TiltedPrior` | `CRPSLoss` (+ monotone head) |

No conditional branching in the loop — composition is by wrapping.

## 5. Direction 1 — Adversarial Prior Refinement

Implements `tab_gan_v2.tex`. Theory → module mapping:

### 5.1 `priors/baselines.py` — the `ℓ★` estimators (Strategy)

Three implementations, increasing cost/fidelity, pluggable because Open Question #1
("which SCM families admit which baseline") demands A/B comparison:

- **`OracleBaseline`** (`ℓ^orc`, recommended default) — forward MC through the
  *known* SCM at generation time. Closed-form when observed features ⊇ parents of
  the target; otherwise Rao-Blackwellized over unobserved parents (sample only
  latent parents, analytic noise density for the last step). Prior-independent →
  a *fixed* reward, avoiding the moving-baseline saddle-point subtlety.
- **`SurrogateBaseline`** — fit a fast kNN/GBM on `D_train`; its test loss
  approximates `ℓ^Bayes` (conditions on `D_train` like the PPD), needs no ψ.
- **`ProgressBaseline`** — reward-free: `R = -Δ_t ℓ_θ(D)` (current loss vs EMA).
  Baseline cancels in the temporal difference; collapse-proof against *both*
  pure-noise and under-identified datasets. No baseline computation at all.

### 5.2 `priors/tilt.py`

SNIS softmax weights `ŵ_i = softmax(β · g_θ)` over the minibatch (Eq. 11), plus
the β↔ε binding (solve for β given KL budget ε via the Donsker–Varadhan
log-partition form, Eq. 8). Pure functions, unit-tested against the closed forms
in Proposition 1.

### 5.3 `priors/shaping.py`

- REINFORCE / score-function estimator (Eq. 15) with batch-mean excess-loss
  baseline for variance reduction — for the discrete SCM structure.
- Reparameterization estimator (Case 2) for continuous knobs (noise scales, edge
  weights, mixing coefficients).
- Gated behind `Prior.log_prob` availability.

### 5.4 `priors/tilted_prior.py` — Decorator

`TiltedPrior(base, model, baseline, beta)`: samples from `base`, computes
`g_θ = ℓ_θ - ℓ★`, exposes the tilt. KL anchor to φ₀ lives here.

### 5.5 `training/scheme.py`

Alternating saddle-point loop (Eq. 16): inner step shifts φ toward high-excess-loss
datasets (KL-anchored), outer step reduces loss on the reweighted distribution.
Two-timescale / stop-gradient option for the moving-baseline caveat (Remark 1 /
Open Q4).

### 5.6 Collapse safeguards (verification targets)

1. Excess-over-optimal reward down-weights pure noise (small `g_θ`).
2. KL anchor to φ₀ bounds drift (budget ε dual to β).
3. Self-correction: as the model improves, `g_θ` falls and mass migrates onward.

Each is a testable property of the implementation, not just prose.

## 6. Direction 2 — Better Regression Losses

Concrete target: TabICL's quantile crossing in `_model/quantile_dist.py`.

> **Updated 2026-06-15** to track adversarial-post-training.tex §7–§9 (proper scoring rules → the
> output head → Cramér variant). Supersedes the original §6.1–§6.3 below.

### 6.1 `losses/crps.py`

CRPS as `2 ∫₀¹ pinball_τ dτ`, computed in closed form by quadrature over the
head's quantile levels. The identity (CRPS = twice the integral of the pinball
loss over levels) is Laio & Tamea (2007) / Gneiting & Ranjan (2011), not
Gneiting & Raftery (2007). Two honest caveats now baked into the paper:

- This is **near-equivalent to TabICL v2's existing 999-level pinball head**
  (already a CRPS quadrature), so "use CRPS" is *not* itself the contribution.
- The summed pinball objective is **separable across levels** — there is no
  term coupling adjacent levels — so it does **not** prevent crossing. CRPS
  does not "pressure against" crossing; the structural fix is the head (§6.2).

The real D2 contributions are the monotone head, the Cramér ridge (§6.x /
paper §9), and the proper-scoring composition with D1. `is_strictly_proper = True`.

### 6.2 `losses/monotone_head.py` — structural fix

Drop-in regression head that **guarantees** non-crossing by construction. It
predicts the **median** quantile `q_τc` (`τc = 1/2`, an exact level since
`m = 999` is odd) plus **non-negative softplus increments accumulated outward
from the median** — subtracted below the median, added above — so
`q_τ1 ≤ … ≤ q_τm` holds by design. Median-out anchoring (rather than cumulating
from the bottom level) concentrates gradient signal at the center where data is
densest, and halves the accumulation depth (≤ (m−1)/2 vs m steps), improving
conditioning **without changing the objective** (paper §8). Replaces the
vendored head via the `adapters/tabicl_head.py` swap point — the one piece of
architecture we override.

> **Supersedes** the earlier "`q_0` + cumulative-softplus-from-the-bottom"
> parametrization. Crossing is treated as *our* observation about v2's
> independent-quantile head, not a cited result; TabICL v2's own remedy is
> post-hoc **sorting / isotonic projection**, which we argue is the wrong fix
> (applied only at inference, so training gradients never see the constraint).

### 6.3 `losses/ordinal.py`

Two framings on discretized targets, with different propriety status:

- **Flat multiclass CE on bins** (TabPFN's route) is the **log score**:
  strictly *proper* but **local** — it depends only on the probability of the
  realized bin, hence blind to the ordering/metric of `Y` (a forecast one bin
  off scores like one at the far end). Proper, so it *can* drive D1, but it
  discards the metric.
- **Distance-weighted ordinal CE** reintroduces the metric but is **not a
  proper scoring rule**, so by the composition condition (§10) it cannot drive
  the D1 curriculum; admissible only via the `ProgressBaseline` escape hatch,
  as an ablation. Only the proper cumulative-link (CORN-style) form composes
  with D1.

### 6.4 `losses/registry.py` — Factory

Config name → `Loss` instance.

### 6.5 Ablation design (decided: independent toggles)

Head ∈ {baseline, monotone} × Loss ∈ {pinball, CRPS, ordinal} as a full grid, so
the analysis can isolate whether the **structural** fix (monotone head), the
**objective** fix (CRPS/ordinal), or both carry the improvement. Cheap to support
because head and loss are already independent seams. (Alternative considered:
ship the coupled monotone-head-+-CRPS as a single contribution — rejected for
weaker ablation story on TabArena.)

## 7. Evaluation

- **Synthetic:** held-out datasets from the prior; train/val loss curves — fast
  iteration signal.
- **Small real benchmark:** fixed OpenML-CC18 regression subset, runnable on the
  3050 Ti within minutes per run; periodic validation checkpoints.
- **TabArena:** eventual validation target (separate later milestone).
- **Metrics:** NLL / CRPS / RMSE, plus an explicit **quantile-crossing rate** for
  Direction 2 (fraction of test points with non-monotone quantiles).

## 8. Cross-cutting engineering standards (PyTorch)

- Device-agnostic (`device = cuda if available else cpu`); model moved once.
- Full reproducibility: seeded `torch` / `cuda` / `numpy` / `random`, seeded
  `torch.Generator` threaded through prior sampling.
- Shape-annotated forward passes; runtime shape asserts in `utils/`.
- Full-state checkpoints (model + optimizer + epoch + prior φ state); `weights_only=True`
  on load.
- AMP-ready training loop (`torch.amp.autocast` + `GradScaler`), grad clipping.
- `optimizer.zero_grad(set_to_none=True)`; `.item()` only for logging.

## 9. Decomposition & sequencing

Each direction is its own spec → plan → implementation cycle. Order (decided):

0. **Foundation** — vendor TabICL, interfaces, adapters, baseline training loop
   that reproduces upstream on the small benchmark. (Prereq for both.)
1. **Direction 1 first (clean)** — adversarial prior refinement against the
   existing (log-score / NLL) loss, exactly as derived in `tab_gan_v2.tex`. Built
   "clean": the baseline (`ℓ^orc`) is hardcoded to the log score for now, no
   `ScoringRule` indirection yet. Establishes the tilt → SNIS → REINFORCE →
   alternating-scheme machinery and its collapse safeguards in isolation.
2. **Direction 2 second** — CRPS / monotone head / ordinal CE, swapped in over a
   stable baseline loop.
3. **Compatibility unification (final task)** — see §10. Generalize the baseline
   to a shared `ScoringRule` so Direction 1 composes with Direction 2's losses.
   Deliberately last: Direction 1 is built clean against log-score first, then
   retrofitted to be loss-agnostic.

## 10. Direction 1 × Direction 2 Compatibility (final task)

**Question:** `tab_gan_v2.tex` is derived around KL. Is the adversarial scheme
(D1) compatible with replacing the loss (D2, CRPS / ordinal)?

**Answer: yes, conditionally.** There are two distinct "KL"s in the tex, at
different levels:

- **Outer KL (Eq. 6, `KL(p̃ ‖ p_φ) ≤ ε`)** — the trust region over the *dataset
  sampling distribution*. The tilt, Prop. 1, β↔ε duality, SNIS, and REINFORCE are
  all downstream of this and are **loss-agnostic** (the tex states Prop. 1 holds
  for any reward `R(D)`). Swapping the loss does nothing here.
- **Per-dataset log score (`ℓ_θ = -log q_θ`)** — this is where the loss matters.
  The anti-collapse spine (`ℓ^orc ≤ ℓ^Bayes ≤ ℓ_θ`, Eq. 4; excess loss differences
  out intrinsic difficulty) relies on the expected log score being minimized at the
  true predictive, i.e. `E[ℓ_θ] = H(true) + KL(true ‖ q_θ)`, so `E[g_θ] = KL ≥ 0`.

**The required property is "strictly proper scoring rule," not "KL specifically."**
For any strictly proper rule the expected score decomposes as
`floor + non-negative divergence-from-optimal`, which is all the anti-collapse
argument uses. CRPS qualifies (its divergence is the L²/energy Bregman divergence
over CDFs instead of KL); the *"why excess loss not raw loss"* remark survives
verbatim with `KL → D_CRPS`. **So D1 ∘ D2 composes.**

**Spec consequences (the actual work of this task):**

1. **Baseline metric must match the training loss.** §5.1 currently computes
   `ℓ^orc = -log p_ε(y - a(x))` (log-score-specific). Introduce a shared
   `ScoringRule` protocol used by both `losses/` and `priors/baselines.py`;
   `OracleBaseline(scoring_rule)` computes the score of the SCM's *true predictive
   CDF* against `y_test` (for CRPS: a cheap forward problem — the noise distribution
   gives the true CDF).
2. **Ordinal loss must be the proper form.** Only the log-likelihood / cumulative-
   link (CORN-style) ordinal loss is a proper scoring rule. Heuristic
   distance-weighted CE is **not proper** → `g_θ` loses meaning and D1 anti-collapse
   breaks for that loss. Use the proper form when combining with D1.
3. **Universal escape hatch.** `ProgressBaseline` (`R = -Δ_t ℓ_θ`) needs no
   proper-scoring assumption (the baseline cancels in the temporal difference), so
   even a non-proper D2 loss can be driven by D1 via the learning-progress reward.

This is sequenced last (§9): D1 ships clean against the log score, then is
retrofitted loss-agnostic via `ScoringRule`.

## 11. Open questions (from theory, to resolve during implementation)

1. Which SCM families admit closed-form `ℓ^orc` vs require MC? (drives baseline choice)
2. Do up-weighted datasets cluster into nameable failure modes? (prior as diagnostic)
3. How much of TabICL's prior exposes tractable `∇_φ log p_φ`? (REINFORCE feasibility)
4. Does the saddle point need two-timescale/trust-region care to avoid oscillation?
5. Can the tilt be pushed to row-level sampling, not just structural prior?
```
