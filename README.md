# TabZZ

Research repository for regression upgrades over [TabICL v2](https://github.com/soda-inria/tabicl) (ICML 2026 SOTA tabular foundation model).

## Motivation — we own the prior

The defining advantage of Prior-Data Fitted Networks over traditional LLMs is that **we own the data-generating process.** The model is trained entirely on synthetic datasets drawn from a prior we control.

Today that prior is hand-built by trial and error. As models scale, that won't hold: prior design I believe that prior design could be **automated, and the natural way to automate it is adversarial** — let the data distribution chase the model's weaknesses. This matters first and foremost at **pre-training**, where the prior *is* the training data; post-training a released checkpoint is the same game run on a frozen model. The catch, familiar from GANs, is that adversarial training is fragile and finely balanced. This repository is a first step toward making adversarial prior generation **robust at both stages** — shaping the prior *during* pre-training, and as a stable post-training reduction.

The key to that robustness is the **aleatoric (noise) floor.** A naive adversary maximizes raw loss; with no noise floor the "hardest" datasets are simply the noisiest, so e.g. the MLP-SCM prior collapses into pure noise — APT-style adversarial pre-training hits exactly this and has to *reinitialize the prior* whenever it degenerates. We instead reward **regret against a strong reference**: a proper scoring rule scored against a GBDT, or — during pre-training — against the prior's own noiseless signal (the `decoupled-icl` branch). The irreducible noise cancels in the subtraction, so the adversary targets *learnable* difficulty and collapse is ruled out by construction.

---

Two contributions, designed to compose:

1. **Direction 1 — Adversarial prior refinement:** reshape the data the model trains on to concentrate on datasets where it underperforms its attainable optimum. Importance-tilted priors (DRO → IS → REINFORCE) at two levels: dataset-level SNIS reweighting and HP-level learnable prior parameters, with a gradient-boosted-tree **regret** reward.
2. **Direction 2 — Better regression losses:** eliminate quantile crossing with CRPS over a **structurally monotone, non-crossing quantile head**.

The two compose because the loss is a strictly proper scoring rule: see the shared `ScoringRule` seam (`interfaces/scoring.py`).

---

## 📄 Paper

### [Adversarial Post-Training of Tabular Foundation Models](paper/adversarial-post-training.pdf)
*From a Prior-Shaping Game to Reweighted Supervised Rounds*

[<img src="paper/figs/thumbnail.png" width="300" align="right" alt="Paper — first page" />](paper/adversarial-post-training.pdf)

> Tabular foundation models are pretrained on synthetic datasets from a fixed, hand-designed prior, then frozen and released. That prior never adapts to the model: it keeps spending capacity on datasets the model has already mastered rather than the ones it fails. We make the data distribution respond to where the model is weak. In general this is a two-player game between the generator and the model, but as post-training of a released checkpoint it reduces to something far simpler. Within a KL ball of the prior, the worst-case data distribution is unique and has a closed form: the prior tilted exponentially by the model's regret against a reference predictor. Importance sampling recovers it from prior samples alone, and the KL trust region survives only as the temperature of a softmax over regrets. Freeze the generator, freeze the reward, and confine the update to low-rank adapters; the instabilities of the full game fall away, and what remains is ordinary reweighted fine-tuning with a guarantee that regret decreases every round. When the loss is a strictly proper scoring rule (CRPS over a structurally non-crossing quantile head), anti-collapse is exact, and the same DRO argument gives a robust loss variant. The loop runs entirely on synthetic data, and with a gradient-boosted-tree reference it trains the model directly against the metric it is evaluated on.

**Read the full paper → [`paper/adversarial-post-training.pdf`](paper/adversarial-post-training.pdf)**

Highlights:

- A first-principles derivation of adversarial data selection: regret reward, unique worst-case tilt, and a two-player game that contains APT-style adversarial pretraining as a special case.
- Importance sampling as the bridge to an unsampleable tilt, with the KL trust region absorbed into a softmax temperature and the ESS-targeted temperature rule.
- The post-training collapse: three freezes, a round-based algorithm, and a regret-descent guarantee, mapped onto the RLHF template.
- A proper-scoring composition theorem, a **median-anchored, monotone-by-construction CRPS head** that removes quantile crossing at the source, and a Cramér-DRO robust loss variant.

<br clear="right" />

---

## Setup

```bash
conda create -n tabzz python=3.11   # 3.11+ supported
conda activate tabzz
pip install -e ".[dev]"             # runtime + test/lint tooling
```

Optional extras:

- `pip install -e ".[regret]"` — CatBoost, the strong GBDT reference for the regret baseline. Without it, `RegretBaseline` falls back to a sklearn HistGBR Gaussian reference (no install needed).

PyTorch ≥ 2.2 is required. For local GPU work install a CUDA build matching your toolkit, e.g.:

```bash
conda install -n tabzz -c conda-forge "pytorch=*=cuda128*"
python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
```

---

## Tests & lint

```bash
conda run -n tabzz python -m pytest tests/ -q   # 277 tests, CPU-only, ~4 min
conda run -n tabzz ruff check .                 # lint
conda run -n tabzz ruff format --check .        # format
```

Tests are CPU-only — the heavy TabICL forward pass is mocked where needed, so no GPU is required.

---

## Repo layout

```text
TabZZ/
├── third_party/tabicl/          # vendored TabICL v2 (git subtree) — PRISTINE, never edit
├── src/tabzz/
│   ├── interfaces/              # pure ABCs / protocols — the seams
│   │   ├── dataset.py           #   SyntheticBatch
│   │   ├── prior.py             #   Prior ABC: sample(), optional log_prob()
│   │   ├── loss.py              #   Loss ABC: per-dataset (B,) unreduced loss
│   │   ├── model.py             #   Model ABC: forward_train()
│   │   └── scoring.py           #   ScoringRule protocol (D1×D2 propriety seam)
│   ├── adapters/                # ONLY files allowed to import from third_party/
│   │   ├── tabicl_prior.py      #   TabICLPrior   (wraps PriorDataset)
│   │   ├── tabicl_model.py      #   TabICLModel   (wraps TabICL nn.Module)
│   │   ├── tabicl_head.py       #   install monotone / decoupled output heads
│   │   ├── tabicl_regressor.py  #   inference wrapper for real-data eval
│   │   ├── scm_factory.py       #   SCM dataset generation (MLP-SCM)
│   │   └── lora.py              #   LoRA adapters for post-training
│   ├── config/base.py           # ModelConfig, PriorConfig, TiltConfig, RoundConfig, …
│   ├── losses/
│   │   ├── crps.py              #   CRPSLoss (strictly proper) + crps_scorer
│   │   ├── monotone_head.py     #   structurally non-crossing quantile head (D2)
│   │   ├── nll.py               #   NLLLoss (classification baseline)
│   │   └── registry.py          #   make_loss factory
│   ├── priors/                  # Direction 1
│   │   ├── tilt.py              #   SNIS weights, ESS-targeted beta solver
│   │   ├── tilted_prior.py      #   TiltedPrior decorator (+ propriety guard)
│   │   ├── baselines/           #   ℓ★ floors: base / sklearn_baseline / regret / factory
│   │   ├── learnable_hp_prior.py#   φ-learnable HP distributions
│   │   ├── hp_guards.py         #   KL / entropy / clamp rail guards
│   │   ├── shaping.py           #   REINFORCE estimator
│   │   └── differentiable_scm.py#   DifferentiableMLPSCM (reparam, Phase B)
│   ├── training/
│   │   ├── loop.py              #   train_step — base loop (Facade)
│   │   ├── reweight.py          #   reweight_loss — IS-weighted aggregation
│   │   └── scheme/              #   alternating.py (saddle / D1) + round_based.py (post-train)
│   ├── eval/                    # metrics, synthetic + real-data benchmarks, regret panel
│   └── utils/                   # seed, device, checkpoint
├── experiments/                 # runnable gates + the paper1 experiment harness
├── tests/                       # unit tests, all CPU
└── pyproject.toml
```

---

## Architecture

The key invariant: `Loss.__call__` returns **unreduced per-dataset losses `(B,)`**, never a scalar. This single contract makes the two directions compose without conditional logic in the training loop:

- Direction 1 multiplies SNIS importance weights onto the `(B,)` vector before summing (`training/reweight.py`).
- Direction 2 swaps the `Loss` implementation; no loop changes.
- Both together: `TiltedPrior` wraps the base prior (Decorator), `CRPSLoss` replaces `NLLLoss` (Strategy), and the shared `ScoringRule` protocol guards that regret stays a valid distance-from-optimal.

```
BasePrior ──► TiltedPrior (Decorator) ──► AlternatingScheme / RoundBasedScheme ──► train_step
                                                                                       │
NLLLoss / CRPSLoss (Strategy, ScoringRule) ◄────────────────────────────────── loss_fn │
```

Vendored TabICL is never imported outside `adapters/` — if upstream releases a new version, only `adapters/` breaks.

---

## Direction 1 — Adversarial Prior Refinement

At each step, weight datasets by how much the model underperforms its attainable loss floor:

```
g_θ(D) = ℓ_θ(D) − ℓ★(D)     # excess loss / regret (non-negative)
ŵ_i = softmax(β · g_i)        # SNIS weights
L̃(θ) = Σ_i ŵ_i · ℓ_θ(D_i)  # tilted objective
```

`β` is the inverse temperature dual to the KL budget; in practice it is solved each step to hit a target effective sample size (`tilt.solve_beta_for_ess`).

**Baselines** (`ℓ★`) estimate the attainable floor per dataset. `make_baseline` constructs them by name; `regret`/`oracle` require a strictly proper loss (the D1×D2 seam):

| Baseline | Name | Cost | Notes |
|---|---|---|---|
| EMA progress | `progress` | Free | No model; universal fallback |
| GBDT regret | `regret` | Medium | CatBoost MultiQuantile (or HistGBR fallback), scored with CRPS — the paper's reward |
| Oracle floor | `oracle` | Free | Zero floor for a normalized proper rule (regret = ℓ_θ) |
| sklearn surrogate | `surrogate` | Low | kNN classifier baseline (classification era) |

```python
import torch
from tabzz.adapters.tabicl_model import TabICLModel
from tabzz.adapters.tabicl_prior import TabICLPrior
from tabzz.config.base import ModelConfig, PriorConfig, TiltConfig
from tabzz.losses.registry import make_loss
from tabzz.priors.baselines import make_baseline
from tabzz.priors.tilted_prior import TiltedPrior
from tabzz.training.scheme import AlternatingScheme

cfg = ModelConfig.tiny()          # tiny() for 4 GB local GPUs
cfg.task = "regression"
model = TabICLModel(cfg, device="cpu")
prior = TabICLPrior(PriorConfig(task="regression"), device="cpu")
loss_fn = make_loss("crps", num_quantiles=cfg.num_quantiles)
baseline = make_baseline("regret", loss_fn)     # GBDT regret reward
tilted = TiltedPrior(prior, model, baseline, loss_fn, beta=1.0)

opt = torch.optim.AdamW(model.trainable_parameters(), lr=1e-4)
scheme = AlternatingScheme(model, tilted, loss_fn, opt, TiltConfig(beta_mode="ess"))

g = torch.Generator().manual_seed(42)
for step in range(1000):
    metrics = scheme.step(g)      # loss / mean_excess / beta / ess_frac
```

`LearnableHPPrior` adds a second level: the SNIS loop shifts which *datasets* the model sees; the φ loop shifts which *kinds* of datasets get generated (with KL/entropy rail guards). See `priors/learnable_hp_prior.py`.

---

## Direction 2 — Better Regression Losses

`CRPSLoss` (strictly proper) over `MonotoneQuantileHead` — softplus cumulative increments around a median anchor make quantile crossing impossible by construction (crossing rate ≡ 0). Enable via `ModelConfig(task="regression", monotone_head=True)`; the head is installed onto the vendored TabICL decoder through `adapters/tabicl_head.py`.

D1 × D2 compose because CRPS is a strictly proper scoring rule, so `g_θ` stays a valid regret — enforced at construction by the `ScoringRule` guard in `TiltedPrior`.

---

## Experiments

```bash
# Direct training loop (from scratch, D1):
python train.py --mode learnable --steps 1000 --device cuda

# Paper-1 harness (named configs in experiments/paper1/configs.py):
python experiments/paper1/run_experiment.py headline         --device cuda   # post-train: tilt + CRPS + monotone head + LoRA
python experiments/paper1/run_experiment.py uniform_control  --device cuda   # compute-matched β=0 ablation (the decisive comparison)
python experiments/paper1/run_experiment.py headline_saddle  --device cuda --refresh-every 8  # saddle pretrain; amortize the CatBoost reference
```

`round` configs (e.g. `headline`) recompute the GBDT regret reference once per round (frozen-regret post-training); `saddle` configs use `--refresh-every N` to recompute it every N steps instead of every step. Local sanity gates live in `experiments/local/` (`l1_checks`, `l2_gate`, `l3_saddle_gate`).

---

## TabArena evaluation

Real-data evaluation on the [TabArena](https://github.com/autogluon/tabarena) regression benchmark lives in `src/tabzz/eval/tabarena/`. It reuses the existing scoring path: each TabArena split is packed into a `SyntheticBatch`, so the same code scores real and synthetic data.

```bash
pip install -e ".[bench]"   # tabarena (git) + openml fallback

# In-context, dev pool, a few splits per task:
python -m experiments.tabarena.run --pool dev --mode in_context --splits-per-task 3 --device cuda
# Real-data finetuning (LoRA-CRPS, early-stop on the native val split):
python -m experiments.tabarena.run --pool dev --mode finetune --splits-per-task 3 --device cuda
# Final numbers on the held-out pool (guarded — must opt in):
python -m experiments.tabarena.run --pool held_out --mode in_context --allow-held-out --device cuda
```

- **Fixed dev / held-out task partition** (`eval/tabarena/partition.json`) prevents method-level benchmark overfitting: tune on `dev`, report once on `held_out` (the held-out pool refuses to run without `--allow-held-out`).
- **Two modes:** `in_context` (single forward pass via the sklearn wrapper) and `finetune` (per-dataset LoRA-CRPS finetuning on the real `train` split, early-stopped on the native `val` split).
- **Seam:** only `eval/tabarena/loader.py` imports `tabarena`; if it (or the heavy extra) is unavailable, the loader transparently reproduces the 10×3 CV protocol from OpenML. The whole harness (and its tests) runs without either dependency installed.

## Branches

- **`master`** — D1 (adversarial prior + GBDT regret) and D2 (CRPS + monotone head), plus the post-training experiment harness.
- **`decoupled-icl`** — pretraining extension: a *decoupled* signal/noise head defines the aleatoric floor during pretraining and tilts on **signal regret** (the model's signal head vs the noiseless privileged label).
