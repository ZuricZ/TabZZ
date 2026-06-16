# TabZZ

Research repository for regression upgrades over [TabICL v2](https://github.com/soda-inria/tabicl) (ICML 2026 SOTA tabular foundation model).

Two independent contributions, designed to compose:

1. **Direction 1 — Adversarial prior refinement:** reshape the synthetic pretraining prior to concentrate sampling mass on datasets where the model underperforms its attainable optimum. Uses importance-tilted priors (DRO → IS → REINFORCE) at two levels: dataset-level SNIS reweighting and HP-level learnable prior parameters.
2. **Direction 2 — Better regression losses:** fix quantile crossing via CRPS, ordinal cross-entropy, and a structurally monotone quantile head. *(in progress)*

---

## 📄 Paper

### [Adversarial Post-Training of Tabular Foundation Models](paper/adversarial-post-training.pdf)
*From a Prior-Shaping Game to Reweighted Supervised Rounds*

[<img src="paper/figs/thumbnail.png" width="300" align="right" alt="Paper — first page" />](paper/adversarial-post-training.pdf)

> Tabular foundation models are pretrained on synthetic datasets drawn from a fixed, hand-designed prior and released as frozen checkpoints. The prior is static: it spends as much effort on datasets the model has mastered as on its weak spots. We develop a training scheme in which the data distribution responds to the model's weaknesses, and show that this scheme — a two-player game in its general form — reduces to a simple procedure when applied as post-training of a released checkpoint. The worst-case data distribution within a KL ball of the prior has a unique closed form (the exponential tilt of the prior by **regret** against a reference predictor); importance sampling estimates it from prior samples alone, and the KL trust region survives as the temperature of a softmax over regrets. Freezing the generator, the reward, and the update (to low-rank adapters) removes the instabilities of the general game one by one, leaving reweighted supervised fine-tuning with a monotone regret-descent guarantee. With a strictly proper scoring rule as the loss — CRPS with a structurally **non-crossing quantile head** — the anti-collapse property is exact, and a robust variant follows from the same DRO argument one level down. The loop uses only synthetic data, and with a gradient-boosted-tree reference it trains the model directly against the competitive metric.

**Read the full paper → [`paper/adversarial-post-training.pdf`](paper/adversarial-post-training.pdf)**

Highlights:

- A first-principles derivation of adversarial data selection: regret reward, unique worst-case tilt, and a two-player game that contains APT-style adversarial pretraining as a special case.
- Importance sampling as the bridge to an unsampleable tilt, with the KL trust region absorbed into a softmax temperature and the ESS-targeted temperature rule.
- The post-training collapse: three freezes, a round-based algorithm, and a regret-descent guarantee, mapped onto the RLHF template.
- A proper-scoring composition theorem, a **median-anchored, monotone-by-construction CRPS head** that removes quantile crossing at the source, and a Cramér-DRO robust loss variant.

<br clear="right" />

---

## Why TabICL

- Full pretraining stack is open (prior, training scripts). TabPFN v3 weights are non-commercial and its training infra is not public.
- Apache 2.0 license — safe to vendor and modify.
- 3-stage architecture (ColEmbedding → RowInteraction → ICLearning) gives clean intervention points: D1 hooks the prior + loop, D2 swaps the output head/loss.
- ~10× faster than TabPFN on H100 → more local ablations per dollar.

---

## Setup

```bash
conda create -n tabzz python=3.13
conda activate tabzz
pip install -e ".[dev]"
```

Requires PyTorch ≥ 2.10 with CUDA 12.8 for local GPU work. Install with:

```bash
conda install -n tabzz -c conda-forge "pytorch=*=cuda128*"
```

Verify CUDA:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
```

---

## Running tests

```bash
conda run -n tabzz python -m pytest tests/ -v
```

All 49 tests should pass. Tests are CPU-only and run in ~20 seconds.

---

## Repo layout

```text
TabZZ/
├── third_party/
│   └── tabicl/          # vendored TabICL v2 (git subtree, pinned) — PRISTINE, never edit
├── src/tabzz/
│   ├── interfaces/      # pure ABCs — the seams between research code and vendored TabICL
│   │   ├── dataset.py   # SyntheticBatch dataclass
│   │   ├── prior.py     # Prior ABC: sample(), optional log_prob()
│   │   ├── loss.py      # Loss ABC: per-dataset (B,) unreduced loss
│   │   └── model.py     # Model ABC: forward_train()
│   ├── adapters/        # Adapter pattern — ONLY files allowed to import from third_party/
│   │   ├── tabicl_prior.py  # TabICLPrior wraps PriorDataset
│   │   └── tabicl_model.py  # TabICLModel wraps TabICL nn.Module
│   ├── config/
│   │   └── base.py      # ModelConfig, PriorConfig, TrainingConfig, TiltConfig (dataclasses)
│   ├── losses/
│   │   └── nll.py       # NLLLoss — baseline CE loss (Direction 2 adds here)
│   ├── priors/          # Direction 1
│   │   ├── baselines.py           # SurrogateBaseline (kNN), ProgressBaseline (EMA)
│   │   ├── tilt.py                # SNIS weights, tilted objective, beta_from_kl_budget
│   │   ├── tilted_prior.py        # TiltedPrior Decorator + WeightedBatch
│   │   ├── shaping.py             # reinforce_grad — REINFORCE estimator for phi
│   │   ├── learnable_hp_prior.py  # LearnableHPPrior — φ-learnable HP distributions
│   │   ├── hp_guards.py           # kl_from_init, entropy_floor, clamp_phi
│   │   └── differentiable_scm.py  # DifferentiableMLPSCM [frozen, reparam=False]
│   ├── training/
│   │   ├── loop.py      # train_step — base training loop (Facade)
│   │   ├── reweight.py  # reweight_loss — IS-weighted aggregation (replaces .mean())
│   │   └── scheme.py    # AlternatingScheme — saddle-point loop (D1 entry point)
│   ├── eval/
│   │   └── synthetic.py # eval_synthetic — held-out synthetic benchmark
│   └── utils/
│       ├── seed.py
│       ├── device.py
│       └── checkpoint.py
├── tests/               # unit tests, all CPU
├── .docs/               # design specs and implementation plans
│   ├── tab_pfn_icl_arch.md                        # TabPFN vs TabICL architecture reference
│   ├── 2026-06-04-tabzz-design.md                 # full design spec
│   ├── 2026-06-04-foundation-direction1-plan.md   # D1 implementation plan
│   └── 2026-06-04-learnable-hp-prior-design.md   # learnable HP prior spec
└── pyproject.toml
```

---

## Architecture

The key design decision: `Loss.__call__` returns **unreduced per-dataset losses `(B,)`** — never a scalar. This single invariant makes the two directions compose without conditional logic in the training loop:

- Direction 1 multiplies SNIS importance weights onto the `(B,)` vector before summing.
- Direction 2 swaps the `Loss` implementation; no loop changes needed.
- Both together: `TiltedPrior` wraps `TabICLPrior` (Decorator), `CRPSLoss` replaces `NLLLoss` (Strategy). No other changes.

```
BasePrior ──► TiltedPrior(Decorator) ──► AlternatingScheme ──► train_step
                                                                     │
NLLLoss / CRPSLoss (Strategy) ◄──────────────────────────── loss_fn │
```

Vendored TabICL is never imported outside `adapters/`. If upstream releases a new version, only `adapters/` breaks.

---

## Direction 1 — Adversarial Prior Refinement

Theory: `tab_gan_v2.tex` (Eq. 7–16).

**Core idea:** At each training step, weight dataset batches by how much the model underperforms its attainable loss floor:

```
g_θ(D) = ℓ_θ(D) − ℓ★(D)     # excess loss (non-negative)
ŵ_i = softmax(β · g_i)        # SNIS weights (Eq. 11)
L̃(θ) = Σ_i ŵ_i · ℓ_θ(D_i)  # tilted objective
```

`β` is the inverse temperature dual to the KL budget `ε` (`beta_from_kl_budget`).

**Baselines** (`ℓ★`) estimate the attainable loss floor per dataset. Any sklearn-compatible estimator works via `SklearnBaseline`:

```python
from tabzz.priors.baselines import SklearnBaseline, ProgressBaseline, nll_scorer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
# from xgboost import XGBClassifier  # drop-in

baseline = ProgressBaseline()                                        # free, no model
baseline = SklearnBaseline(KNeighborsClassifier(n_neighbors=5))     # kNN (default)
baseline = SklearnBaseline(RandomForestClassifier(n_estimators=50)) # RF
baseline = SklearnBaseline(XGBClassifier(n_estimators=50))          # XGB

# Custom scoring for Direction 2 (CRPS):
# baseline = SklearnBaseline(QuantileRegressor(), scoring_fn=crps_scorer)
```

`SklearnBaseline` clones the estimator fresh per dataset — the original is never mutated. `SurrogateBaseline` is a backward-compatible alias for `SklearnBaseline(KNeighborsClassifier(5))`. `scoring_fn` defaults to `nll_scorer` (predict_proba + cross-entropy); swap it for a CRPS scorer when Direction 2 lands.

| Baseline | Class | Cost | Notes |
|---|---|---|---|
| EMA progress | `ProgressBaseline` | Free | No model needed; universal fallback |
| kNN surrogate | `SklearnBaseline(KNeighborsClassifier())` | Low | Default; same as old `SurrogateBaseline` |
| Random Forest | `SklearnBaseline(RandomForestClassifier())` | Medium | Tighter floor than kNN |
| XGBoost | `SklearnBaseline(XGBClassifier())` | Medium | Tightest floor for tabular data |

---

**Entry point:**

```python
from tabzz.adapters.tabicl_prior import TabICLPrior
from tabzz.adapters.tabicl_model import TabICLModel
from tabzz.config.base import ModelConfig, PriorConfig, TiltConfig
from tabzz.losses.nll import NLLLoss
from tabzz.priors.baselines import SurrogateBaseline
from tabzz.priors.tilted_prior import TiltedPrior
from tabzz.training.scheme import AlternatingScheme
import torch

model = TabICLModel(ModelConfig.tiny())
prior = TabICLPrior(PriorConfig(), device="cpu")
loss_fn = NLLLoss()
baseline = SurrogateBaseline()
tilted = TiltedPrior(base=prior, model=model, baseline=baseline, loss_fn=loss_fn, beta=1.0)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
scheme = AlternatingScheme(model, tilted, loss_fn, optimizer, TiltConfig())

generator = torch.Generator().manual_seed(42)
for step in range(1000):
    metrics = scheme.step(generator)
    if step % 100 == 0:
        print(step, metrics)
```

### Learnable HP prior

`LearnableHPPrior` extends D1 by making the meta-distribution parameters φ of the
SCM prior learnable. This adds a second level of adversarial pressure: the SNIS loop
shifts which *datasets* the model trains on; the HP prior loop shifts which *kinds* of
datasets get generated.

φ covers all hyperparameters in `DEFAULT_SAMPLED_HP`: noise scale, MLP depth, activation
type, causal structure flags, dropout probability, etc. Two gradient paths:

- **Phase A (active):** REINFORCE for all φ via `log_prob` — works with existing
  `reinforce_grad` and `AlternatingScheme`.
- **Phase B (frozen, `reparam=False`):** Reparameterization for continuous φ flowing
  through `DifferentiableMLPSCM` weight initialisation. Activate with
  `prior.unfreeze_reparam()`.

Rail guards prevent φ from walking into degenerate regions: KL(φ ‖ φ₀) penalty anchors
to the original HP distribution, an entropy floor keeps discrete choices diverse, and
hard parameter clamps block NaN-inducing values.

```python
import torch
from tabzz.adapters.tabicl_model import TabICLModel
from tabzz.config.base import ModelConfig, TiltConfig, LearnableHPConfig
from tabzz.losses.nll import NLLLoss
from tabzz.priors.learnable_hp_prior import LearnableHPPrior
from tabzz.priors.baselines import ProgressBaseline
from tabzz.priors.tilted_prior import TiltedPrior
from tabzz.training.scheme import AlternatingScheme

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = TabICLModel(ModelConfig.tiny(), device=str(device))
hp_prior = LearnableHPPrior(LearnableHPConfig(), device=str(device))  # φ learnable
baseline = ProgressBaseline()
loss_fn = NLLLoss()

tilted = TiltedPrior(
    base=hp_prior, model=model, baseline=baseline, loss_fn=loss_fn, beta=1.0
)

theta_optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
phi_optimizer = torch.optim.AdamW(hp_prior.parameters(), lr=1e-3)  # separate lr

scheme = AlternatingScheme(
    model=model,
    tilted_prior=tilted,
    loss_fn=loss_fn,
    optimizer=theta_optimizer,
    tilt_cfg=TiltConfig(),
    phi_optimizer=phi_optimizer,
    guard_cfg=LearnableHPConfig(),
)

generator = torch.Generator().manual_seed(42)
for step in range(1000):
    metrics = scheme.step(generator)
    if step % 100 == 0:
        print(step, metrics)  # includes "kl_phi" and "mean_phi_entropy"

# Activate reparameterisation path when ready:
# hp_prior.unfreeze_reparam()
```

---

## Direction 2 — Better Regression Losses *(planned)*

Targets TabICL's quantile crossing problem. Planned additions under `losses/`:

- `crps.py` — Continuous Ranked Probability Score (strictly proper, D1-compatible)
- `ordinal.py` — ordinal cross-entropy (proper form)
- `monotone_head.py` — structurally non-crossing quantile head (softplus cumulative increments)

D1 × D2 composition is valid for CRPS (strictly proper scoring rule → `g_θ` stays non-negative). The oracle baseline must use the same scoring rule as the active loss.

---

## Design references

- Design spec: `.docs/2026-06-04-tabzz-design.md`
- Architecture reference (TabPFN vs TabICL): `.docs/tab_pfn_icl_arch.md`
- D1 implementation plan: `.docs/2026-06-04-foundation-direction1-plan.md`
- Learnable HP prior spec: `.docs/2026-06-04-learnable-hp-prior-design.md`
- Theory: `tab_gan_v2.tex` (adversarial prior, Eq. 7–16)
