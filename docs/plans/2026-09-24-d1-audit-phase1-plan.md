# D1 Audit — Phase 1 (fix everything) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix every defect F0–F19 from the 2026-09-24 audit and make the corrections D1–D3, so that the next experiments test the method rather than bugs.

**Architecture:** Replace the two training schemes with one `TrainingScheme` (F0) built from two Strategies:
- a `Reward` (declares `differentiable`);
- an `Adversary` (declares `mode`: closed_form, reinforce or pathwise).

`TiltedPrior` stays the D1 Decorator: it samples, cross-fits, scores and tilts. The loop:
1. pre-scores `reward_refresh_every` fresh batches with a frozen θ snapshot;
2. trains on each batch exactly once;
3. runs the adversary step at refresh time (or every step, for pathwise).

The prior, reference, model and eval fixes (F2, F5–F7, F14–F19) are local changes behind the existing seams.

**Tech Stack:** Python 3.13, PyTorch 2.10, numpy, pandas, CatBoost, sklearn, pytest. Conda env `tabzz`.

**Spec:** `docs/design/2026-09-24-d1-audit-and-reset-design.md`. Read §3 (F0–F19, D1–D3) before starting any task. Background reading: §4 (conceptual issues) and `docs/research/2026-09-24-literature-comparison.md`.

## Global Constraints

- Never edit anything under `third_party/`. Overrides go in `src/tabzz/adapters/`.
- Only files in `src/tabzz/adapters/` may contain `from tabicl` or `import tabicl`.
- `Loss.__call__` returns unreduced `(B,)`. There is no `.mean()` inside a Loss.
- Split train/test with `train_sizes.min()` everywhere.
- `TabICLModel.forward_train` keeps calling `module._train_forward()` directly.
- `col_feature_group=False` for from-scratch models.
- `TiltedPrior.sample` saves and restores `self.model.module.training` (not `self.model.training`).
- Python 3.13 modern typing (`X | Y`, `list[X]`). Never `from __future__ import annotations`.
- Google-style docstrings (Args/Returns/Raises, 4-space indent). Comments only for a non-obvious WHY.
- Commit messages carry no `Co-Authored-By` lines referencing Claude or Anthropic (user's global rule).
- Do not commit anything under `paper/` unless Task 19 says so. The user has uncommitted edits there.
- Test commands:
  - fast: `conda run -n tabzz python -m pytest tests/ -q`
  - full: `conda run -n tabzz python -m pytest tests/ -m '' -q`
- Every task writes the failing test first, sees it fail, implements, sees it pass, then commits.

## Review Focus

Listed most likely first; each is pinned by a test in the task named.

1. **A batch in which every dataset is degenerate or unscorable.** Expect all g = 0, uniform tilt
   weights, a REINFORCE step that is a no-op (not a crash, not NaN), and a finite loss. Pinned in
   Task 4 (`test_reinforce_all_invalid_is_noop`) and Task 6 (`test_scheme_all_invalid_batch_trains`).
2. **Cross-fitting with fewer than 2 query rows** (e.g. `max_seq_len=32` with `max_train_size=0.97`).
   Expect a clear `ValueError` naming the row count, not an index error deep in the model. Pinned in
   Task 2 (`test_split_query_rows_needs_two_rows`).
3. **β saturation when g has a tiny spread.** Expect β to hit `beta_max` and the metric
   `beta_saturated=True` to be logged. There must be no silent near-uniform tilt. Pinned in Task 1
   (`test_solve_beta_saturates`) and Task 6 (`test_scheme_reports_beta_saturation`).
4. **A family never sampled yet under `reshape_family`.** Expect finite probabilities: unseen
   families take the mean of the seen ḡ, with no NaN. Pinned in Task 4
   (`test_family_adversary_unseen_family_finite`).
5. **`reshape_hp` with `reward_refresh_every > 1`.** φ may change only on refresh steps, because a
   stale log-prob graph would error or bias. Pinned in Task 6 (`test_reshape_hp_phi_moves_only_on_refresh`).

## File map

**Created:**

| File | Role |
|---|---|
| `src/tabzz/utils/batch_rows.py` | `detach_batch`, `select_query_rows`, `split_query_rows` (F8) |
| `src/tabzz/priors/rewards.py` | `Reward`, `RewardOut`, `RegretReward`, `RawLossReward` (F0, F7, F9) |
| `src/tabzz/priors/family_mixture.py` | `FamilyMixturePrior` (F0 `reshape_family` interface) |
| `src/tabzz/priors/degenerate.py` | `is_degenerate` (F7 layer 1) |
| `src/tabzz/training/scheme/adversaries.py` | `Adversary`, `AdversaryContext`, `NoAdversary`, `ReweightAdversary`, `ReinforceHPAdversary`, `FamilyMixtureAdversary`, `guard_penalty` (F0, F11, F12) |
| `src/tabzz/training/scheme/anchors.py` | `Anchor`, `L2SPAnchor`, `DistillAnchor` (F3) |
| `src/tabzz/training/scheme/unified.py` | `TrainingScheme`, `validate_combination` (F0, F1, F4, F13) |
| `src/tabzz/training/scheme/build.py` | `build_scheme` (F0, F11) |
| `src/tabzz/adapters/upstream_hp.py` | `sample_upstream_hp_dicts` (F6) |
| `src/tabzz/eval/stats.py` | `PairedResult`, `paired_task_level` (F16) |
| `src/tabzz/eval/slices.py` | `freeze_tilted_slice`, `load_slice` (F17) |
| `src/tabzz/eval/tabarena/overlap.py` | `fingerprint`, `assert_disjoint` (F19) |
| `experiments/tabarena/check_overlap.py` | CLI for F19 |
| `experiments/local/phase1_smoke.py` | Phase-1 exit smoke |
| `tests/helpers.py` | shared `RegressionMockPrior`, `tiny_regression_model` |
| `tests/test_batch_rows.py`, `test_rewards.py`, `test_adversaries.py`, `test_anchors.py`, `test_unified_scheme.py`, `test_pathwise_contract.py`, `test_build_scheme.py`, `test_trainable_modes.py`, `test_upstream_hp.py`, `test_degenerate.py`, `test_determinism.py`, `test_eval_stats.py`, `test_slices.py`, `test_overlap.py` | tests |

**Modified:**

| File | Change |
|---|---|
| `src/tabzz/priors/tilt.py` | F4: `solve_beta_for_ess` doubling bracket, `ess_fraction` |
| `src/tabzz/priors/tilted_prior.py` | Reward-based, cross-fit, ESS-β, valid mask, log_prob capture |
| `src/tabzz/config/base.py` | Add `SchemeConfig`, `ModelConfig.trainable`, `PriorConfig.min_target_std/max_resample`. Remove `TiltConfig`/`RoundConfig` (Task 9) |
| `src/tabzz/adapters/lora.py` | F2 `set_trainable`, LoRA on the released decoder |
| `src/tabzz/adapters/tabicl_model.py` | F2 apply trainable mode |
| `src/tabzz/adapters/tabicl_prior.py` | F6 upstream HPs, F7 reject, F14 per-dataset seeds |
| `src/tabzz/adapters/scm_factory.py` | F12 `prior_type=` arg, F15 train-row re-standardization |
| `src/tabzz/priors/learnable_hp_prior.py` | F5, F7, F12, F14 |
| `src/tabzz/priors/differentiable_scm.py` | F15 |
| `src/tabzz/priors/hp_guards.py` | F5 `CLAMP_BOUNDS` for `*_log_std` |
| `src/tabzz/priors/baselines/regret.py` | F7 `last_valid`, F18 199 anchors + tail extrapolation + OOF σ |
| `src/tabzz/priors/baselines/tabpfn.py` | F7 `last_valid`, F18 tail extrapolation |
| `src/tabzz/utils/seed.py` | `seed_all` |
| `experiments/paper1/configs.py` | `scheme_cfg` presets, G1/G2 configs, drop `learnable_crps` |
| `experiments/paper1/run_experiment.py` | one `_run` loop, seed before model build (F14), `--lr/--gamma` |
| `experiments/tabarena/run.py` | F18 ensembling parity guard |
| `experiments/local/compare_tilt_uniform.py`, `compare_reshaping.py` | F16/F17 |
| `experiments/paper1/RESULTS.md` | D1 annotation |
| `docs/README.md` | plan index row, spec status |

**Deleted (Task 9):**
- `src/tabzz/training/scheme/alternating.py` and `round_based.py`;
- `experiments/local/l1_checks.py`, `l2_gate.py` and `l3_saddle_gate.py`. They are obsolete gates for invalidated results, recoverable from git and replaced by `phase1_smoke.py`.

---

## Part 0 — Setup

### Task 0: Branch and baseline

**Files:** none.

- [ ] **Step 1: Create the branch.** Carry the user's uncommitted `paper/` edits along untouched.

```bash
git switch feat/reshaping-fidelity
git switch -c fix/d1-audit
git status --short
```
Expected: only `paper/` files are shown as modified or untracked.

- [ ] **Step 2: Record the baseline test result.**

```bash
conda run -n tabzz python -m pytest tests/ -q 2>&1 | tail -3
```
Expected: all pass (about 257 selected). Write the pass count in your task report; later tasks must not reduce it except where a task explicitly deletes tests.

- [ ] **Step 3: Create the shared test helpers.**

Create `tests/helpers.py`:

```python
"""Shared test fixtures: a fast regression mock prior and a tiny model."""

import torch

from tabzz.adapters.tabicl_model import TabICLModel
from tabzz.config.base import ModelConfig
from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.interfaces.prior import Prior


class RegressionMockPrior(Prior):
    """Random regression batches with float targets; no SCM, no log_prob.

    Args:
        batch_size: Default datasets per batch (read by schemes).
        max_features: Feature width H.
        seq_len: Rows per dataset T.
        train_frac: Fraction of rows used as context.
        constant_y: If True, every target is 0.0 (a degenerate dataset).
    """

    def __init__(
        self,
        batch_size: int = 2,
        max_features: int = 5,
        seq_len: int = 32,
        train_frac: float = 0.5,
        constant_y: bool = False,
    ) -> None:
        self.batch_size = batch_size
        self.max_features = max_features
        self.seq_len = seq_len
        self.train_frac = train_frac
        self.constant_y = constant_y
        self.calls = 0

    def sample(self, batch_size: int, *, generator: torch.Generator) -> SyntheticBatch:
        """Draw one random regression batch.

        Args:
            batch_size: Number of datasets.
            generator: Torch RNG.

        Returns:
            A regression SyntheticBatch.
        """
        self.calls += 1
        B, T, H = batch_size, self.seq_len, self.max_features
        n = int(T * self.train_frac)
        X = torch.rand(B, T, H, generator=generator)
        y = torch.zeros(B, T) if self.constant_y else torch.rand(B, T, generator=generator)
        return SyntheticBatch(
            X=X,
            y=y,
            d=torch.full((B,), H, dtype=torch.long),
            seq_lens=torch.full((B,), T, dtype=torch.long),
            train_sizes=torch.full((B,), n, dtype=torch.long),
            task="regression",
        )


def tiny_regression_model(lora_rank: int = 0) -> TabICLModel:
    """Build the tiny from-scratch regression TabICL on CPU.

    Args:
        lora_rank: LoRA rank (0 disables LoRA).

    Returns:
        A TabICLModel.
    """
    cfg = ModelConfig.tiny()
    cfg.task = "regression"
    cfg.lora_rank = lora_rank
    return TabICLModel(cfg, device="cpu")
```

- [ ] **Step 4: Commit.**

```bash
git add tests/helpers.py
git commit -m "test: shared regression mock prior and tiny model helpers"
```

---

## Part A — Unified training scheme (F0, F1, F3, F4, F8, F9, F10, F11, F13)

### Task 1: β solver reaches ESS targets (F4)

**Files:**
- Modify: `src/tabzz/priors/tilt.py` (`solve_beta_for_ess`, add `ess_fraction`)
- Test: `tests/test_tilt.py` (append)

**Interfaces:**
- Produces: `solve_beta_for_ess(g: Tensor, target_frac: float, beta_min: float = 0.0, beta_max: float = 1e4, n_iter: int = 60) -> float`
- Produces: `ess_fraction(weights: Tensor) -> float`, which returns ESS/B for normalized weights.

- [ ] **Step 1: Write the failing tests.** Append to `tests/test_tilt.py`:

```python
def test_solve_beta_reaches_target_for_small_g():
    """g in CRPS units (~0.03) needs beta far above the old cap of 20 (audit F4)."""
    from tabzz.priors.tilt import ess_fraction, snis_weights, solve_beta_for_ess

    g = torch.linspace(0.0, 0.06, 16)
    beta = solve_beta_for_ess(g, target_frac=0.5)
    assert beta > 20.0
    assert abs(ess_fraction(snis_weights(g, beta)) - 0.5) < 0.02


def test_solve_beta_constant_g_returns_zero():
    from tabzz.priors.tilt import solve_beta_for_ess

    assert solve_beta_for_ess(torch.full((8,), 0.3), target_frac=0.5) == 0.0


def test_solve_beta_saturates():
    """A spread too small to reach the target within beta_max returns ~beta_max."""
    from tabzz.priors.tilt import ess_fraction, snis_weights, solve_beta_for_ess

    g = torch.tensor([0.0, 1e-10, 2e-10, 3e-10])
    beta = solve_beta_for_ess(g, target_frac=0.5, beta_max=1e4)
    assert beta > 0.99e4
    assert ess_fraction(snis_weights(g, beta)) > 0.55


def test_ess_fraction_uniform_is_one():
    from tabzz.priors.tilt import ess_fraction

    assert abs(ess_fraction(torch.full((10,), 0.1)) - 1.0) < 1e-6
```

- [ ] **Step 2: Run them and confirm they fail.**

Run: `conda run -n tabzz python -m pytest tests/test_tilt.py -q`
Expected: FAIL with `ImportError: cannot import name 'ess_fraction'`.

- [ ] **Step 3: Implement.** In `src/tabzz/priors/tilt.py`, replace `solve_beta_for_ess` entirely and add `ess_fraction`:

```python
def ess_fraction(weights: Tensor) -> float:
    """Effective-sample-size fraction ESS / B for normalized weights.

    Args:
        weights: (B,) non-negative weights summing to 1.

    Returns:
        (1 / Σ wᵢ²) / B, in (0, 1].
    """
    w = weights.detach().float()
    return float(1.0 / (w**2).sum().item()) / w.numel()


def solve_beta_for_ess(
    g: Tensor,
    target_frac: float,
    beta_min: float = 0.0,
    beta_max: float = 1e4,
    n_iter: int = 60,
) -> float:
    """Find β such that ESS(β) / B ≈ target_frac.

    The upper bracket doubles from 1 until ESS drops below the target (or
    beta_max is hit), then bisects. The old fixed cap of 20 could not reach the
    target when g is in CRPS units (~0.03) — audit F4. If the target is still
    not reached at beta_max, beta_max is returned; callers log that as saturation.

    Args:
        g: Per-dataset rewards (B,), no gradient required.
        target_frac: Target ESS / B in (0, 1).
        beta_min: Lower bound. Defaults to 0.0 (uniform weights).
        beta_max: Upper bound for the doubling bracket. Defaults to 1e4.
        n_iter: Bisection iterations. Defaults to 60.

    Returns:
        β (float). 0.0 when g is constant or B < 2.
    """
    g = g.detach().float()
    B = g.shape[0]
    if B < 2 or float(g.max() - g.min()) < 1e-12:
        return float(beta_min)
    target_ess = target_frac * B

    def ess(beta: float) -> float:
        log_w = beta * g
        w = (log_w - log_w.max()).exp()
        return float((w.sum() ** 2) / (w**2).sum())

    hi = max(beta_min, 1.0)
    while ess(hi) > target_ess and hi < beta_max:
        hi = min(hi * 2.0, beta_max)
    lo = beta_min
    for _ in range(n_iter):
        mid = (lo + hi) / 2.0
        if ess(mid) > target_ess:
            lo = mid
        else:
            hi = mid
    return float((lo + hi) / 2.0)
```

- [ ] **Step 4: Run the tests and the existing β-solver tests.**

Run: `conda run -n tabzz python -m pytest tests/test_tilt.py tests/test_p5_saddle_polish.py -q`
Expected: PASS. `test_solve_beta_for_ess_uniform_g` expects a finite float ≥ 0; 0.0 satisfies it.

- [ ] **Step 5: Commit.**

```bash
git add src/tabzz/priors/tilt.py tests/test_tilt.py
git commit -m "fix(tilt): ESS beta solver doubles its bracket up to 1e4; add ess_fraction (F4)"
```

### Task 2: Row helpers for cross-fitting (F8)

**Files:**
- Create: `src/tabzz/utils/batch_rows.py`
- Test: `tests/test_batch_rows.py`

**Interfaces:**
- Produces:
  - `detach_batch(batch: SyntheticBatch) -> SyntheticBatch`
  - `select_query_rows(batch: SyntheticBatch, idx: Tensor) -> SyntheticBatch`
  - `split_query_rows(batch: SyntheticBatch, generator: torch.Generator) -> tuple[SyntheticBatch, SyntheticBatch]`, which returns `(score_batch, loss_batch)`.

- [ ] **Step 1: Write the failing tests.** Create `tests/test_batch_rows.py`:

```python
import pytest
import torch

from tabzz.utils.batch_rows import detach_batch, select_query_rows, split_query_rows
from tests.helpers import RegressionMockPrior


def _batch(T=32, frac=0.5):
    g = torch.Generator().manual_seed(0)
    return RegressionMockPrior(batch_size=3, seq_len=T, train_frac=frac).sample(3, generator=g)


def test_split_query_rows_disjoint_and_keeps_context():
    b = _batch()
    n = int(b.train_sizes.min())
    g = torch.Generator().manual_seed(1)
    score, loss = split_query_rows(b, g)
    # Context rows identical and first in both.
    assert torch.equal(score.X[:, :n], b.X[:, :n]) and torch.equal(loss.X[:, :n], b.X[:, :n])
    # Query rows partition the original query rows (match by row content).
    def rows(x):
        return {tuple(r.tolist()) for r in x[0, n:]}
    s, l_ = rows(score.X), rows(loss.X)
    assert s.isdisjoint(l_)
    assert s | l_ == rows(b.X)
    assert int(score.train_sizes.min()) == n and int(loss.train_sizes.min()) == n


def test_split_query_rows_needs_two_rows():
    b = _batch(T=32, frac=0.97)  # 31 context rows -> 1 query row
    with pytest.raises(ValueError, match="query rows"):
        split_query_rows(b, torch.Generator().manual_seed(0))


def test_select_query_rows_preserves_grad():
    b = _batch()
    X = b.X.clone().requires_grad_(True)
    from dataclasses import replace

    b = replace(b, X=X)
    n = int(b.train_sizes.min())
    sub = select_query_rows(b, torch.tensor([n, n + 2]))
    sub.X.sum().backward()
    assert X.grad is not None and X.grad.abs().sum() > 0


def test_detach_batch():
    b = _batch()
    from dataclasses import replace

    b = replace(b, X=b.X.clone().requires_grad_(True))
    assert not detach_batch(b).X.requires_grad
```

- [ ] **Step 2: Run the tests and confirm they fail.**

Run: `conda run -n tabzz python -m pytest tests/test_batch_rows.py -q`
Expected: FAIL with `ModuleNotFoundError: tabzz.utils.batch_rows`.

- [ ] **Step 3: Implement.** Create `src/tabzz/utils/batch_rows.py`:

```python
"""Row-level views of a SyntheticBatch (cross-fitting, detaching).

Cross-fitting (audit F8) scores the tilt reward on one half of each dataset's
query rows and trains on the other half, so the tilt weight is independent of
the targets the loss is scored on. TabICL query rows attend only to context
rows, so dropping query rows does not change the predictions for the rest.
"""

from dataclasses import replace

import torch
from torch import Tensor

from tabzz.interfaces.dataset import SyntheticBatch


def detach_batch(batch: SyntheticBatch) -> SyntheticBatch:
    """Return a view of ``batch`` with X and y detached from any autograd graph.

    Args:
        batch: A SyntheticBatch, possibly carrying grad to prior parameters.

    Returns:
        The same batch with detached X and y.
    """
    return replace(batch, X=batch.X.detach(), y=batch.y.detach())


def select_query_rows(batch: SyntheticBatch, idx: Tensor) -> SyntheticBatch:
    """Keep every context row plus the query rows at absolute positions ``idx``.

    Args:
        batch: Source batch; context is the first ``train_sizes.min()`` rows.
        idx: 1-D tensor of absolute row indices, each >= ``train_sizes.min()``.

    Returns:
        A batch with the context rows first, then the selected query rows in
        ascending order; ``train_sizes`` set to the common context size.
    """
    n = int(batch.train_sizes.min().item())
    keep = torch.cat([torch.arange(n), idx.detach().cpu().sort().values]).to(batch.X.device)
    t_new = int(keep.numel())
    return replace(
        batch,
        X=batch.X[:, keep],
        y=batch.y[:, keep],
        seq_lens=torch.full_like(batch.seq_lens, t_new),
        train_sizes=torch.full_like(batch.train_sizes, n),
    )


def split_query_rows(
    batch: SyntheticBatch, generator: torch.Generator
) -> tuple[SyntheticBatch, SyntheticBatch]:
    """Split the query rows into disjoint (score, loss) halves over shared context.

    Args:
        batch: Source batch.
        generator: CPU torch RNG for the row permutation.

    Returns:
        ``(score_batch, loss_batch)``. The score half has ``m // 2`` query rows,
        the loss half the remaining ``m - m // 2``.

    Raises:
        ValueError: If the batch has fewer than 2 query rows.
    """
    n = int(batch.train_sizes.min().item())
    m = int(batch.X.shape[1]) - n
    if m < 2:
        raise ValueError(f"cross-fitting needs >= 2 query rows, got {m} (T={batch.X.shape[1]}, context={n})")
    perm = torch.randperm(m, generator=generator) + n
    half = m // 2
    return select_query_rows(batch, perm[:half]), select_query_rows(batch, perm[half:])
```

- [ ] **Step 4: Run the tests and confirm they pass.**

Run: `conda run -n tabzz python -m pytest tests/test_batch_rows.py -q`
Expected: PASS.

- [ ] **Step 5: Commit.**

```bash
git add src/tabzz/utils/batch_rows.py tests/test_batch_rows.py
git commit -m "feat(utils): row helpers for cross-fitted regret (F8)"
```

### Task 3: Reward strategies and a Reward-based TiltedPrior (F0, F7-consumer, F8, F9, F13)

**Files:**
- Create: `src/tabzz/priors/rewards.py`
- Modify: `src/tabzz/priors/tilted_prior.py` (full rewrite, backward-compatible constructor)
- Test: `tests/test_rewards.py`

**Interfaces:**
- Consumes: `split_query_rows`, `detach_batch` (Task 2); `solve_beta_for_ess` (Task 1).
- Produces:
  - `RewardOut(g: Tensor, valid: Tensor)`.
  - `Reward` ABC:
    - `differentiable: bool`
    - `__call__(model, batch) -> RewardOut`, computed under no_grad; the caller sets eval mode.
    - `objective(model, batch) -> Tensor` of shape `(B,)` with grad.
    - `observe(mean_loss: float) -> None`.
  - `RegretReward(loss_fn, baseline, clamp=True)`: `differentiable=False`. It reads `baseline.last_valid` if present and calls `baseline.update` in `observe`.
  - `RawLossReward(loss_fn)`: `differentiable=True`.
  - `WeightedBatch` fields: `batch, weights, excess, loss_batch, score_batch, valid, beta, beta_saturated, log_prob, meta`.
  - Constructor: `TiltedPrior(base, model, baseline=None, loss_fn=None, beta=1.0, *, reward=None, beta_mode="fixed", ess_target_frac=0.5, beta_max=1e4, cross_fit=False)`. The legacy `(baseline, loss_fn)` pair is shorthand for `reward=RegretReward(loss_fn, baseline)`, so old callers and tests keep working until Task 9.

- [ ] **Step 1: Write the failing tests.** Create `tests/test_rewards.py`:

```python
import pytest
import torch

from tabzz.losses.registry import make_loss
from tabzz.priors.baselines import OracleBaseline, ProgressBaseline
from tabzz.priors.rewards import RawLossReward, RegretReward
from tabzz.priors.tilted_prior import TiltedPrior
from tests.helpers import RegressionMockPrior, tiny_regression_model


def _crps():
    return make_loss("crps", num_quantiles=999)


class _InvalidatingBaseline(OracleBaseline):
    """Oracle floor that marks dataset 0 unscorable (like a degenerate GBDT fit)."""

    def __call__(self, batch):
        out = super().__call__(batch)
        self.last_valid = torch.ones(out.shape[0], dtype=torch.bool)
        self.last_valid[0] = False
        return out


def test_regret_reward_zeroes_invalid_datasets():
    loss_fn = _crps()
    model = tiny_regression_model()
    b = RegressionMockPrior(batch_size=3).sample(3, generator=torch.Generator().manual_seed(0))
    out = RegretReward(loss_fn, _InvalidatingBaseline(loss_fn))(model, b)
    assert out.g.shape == (3,) and out.valid.tolist() == [False, True, True]
    assert out.g[0] == 0.0 and (out.g[1:] > 0).all()


class _ImproperLoss:
    """Stub scoring rule flagged not strictly proper (NLL is proper, so it can't be used)."""

    is_strictly_proper = False

    def __call__(self, prediction, batch):
        return torch.zeros(prediction.shape[0])


def test_regret_reward_requires_proper_loss():
    with pytest.raises(TypeError, match="strictly proper"):
        RegretReward(_ImproperLoss(), OracleBaseline(_crps()))


def test_regret_reward_observe_updates_progress_baseline():
    """F9: ProgressBaseline.update must be driven by the scheme via observe()."""
    base = ProgressBaseline()
    RegretReward(_crps(), base, clamp=True).observe(0.7)
    b = RegressionMockPrior().sample(2, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(base(b), torch.full((2,), 0.7))


def test_raw_loss_reward_objective_has_grad_to_data():
    model = tiny_regression_model()
    b = RegressionMockPrior().sample(2, generator=torch.Generator().manual_seed(0))
    from dataclasses import replace

    X = b.X.clone().requires_grad_(True)
    obj = RawLossReward(_crps()).objective(model, replace(b, X=X))
    obj.sum().backward()
    assert X.grad is not None and X.grad.abs().sum() > 0
    assert RawLossReward(_crps()).differentiable and not RegretReward(_crps(), OracleBaseline(_crps())).differentiable


def test_tilted_prior_cross_fit_ess_and_logprob_capture():
    loss_fn = _crps()
    model = tiny_regression_model()
    prior = RegressionMockPrior(batch_size=8)
    tp = TiltedPrior(
        prior, model, reward=RegretReward(loss_fn, OracleBaseline(loss_fn)),
        beta_mode="ess", ess_target_frac=0.5, cross_fit=True,
    )
    model.train()
    wb = tp.sample(8, generator=torch.Generator().manual_seed(0))
    assert model.module.training is True  # module flag restored after stop-grad scoring
    n = int(wb.batch.train_sizes.min())
    m = wb.batch.X.shape[1] - n
    assert wb.score_batch.X.shape[1] == n + m // 2
    assert wb.loss_batch.X.shape[1] == n + (m - m // 2)
    assert wb.log_prob is None  # mock prior has no log_prob
    from tabzz.priors.tilt import ess_fraction

    assert abs(ess_fraction(wb.weights) - 0.5) < 0.05 or wb.beta_saturated


def test_tilted_prior_legacy_constructor_still_works():
    loss_fn = _crps()
    tp = TiltedPrior(RegressionMockPrior(), tiny_regression_model(), OracleBaseline(loss_fn), loss_fn, beta=0.0)
    wb = tp.sample(2, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(wb.weights, torch.full((2,), 0.5))
    assert wb.loss_batch is wb.batch and wb.valid.all()
```

- [ ] **Step 2: Run the tests and confirm they fail.**

Run: `conda run -n tabzz python -m pytest tests/test_rewards.py -q`
Expected: FAIL with `ModuleNotFoundError: tabzz.priors.rewards`.

- [ ] **Step 3: Implement `rewards.py`.** Create `src/tabzz/priors/rewards.py`:

```python
"""Reward strategies for the D1 tilt (spec F0).

A Reward scores a batch per dataset. `differentiable` declares whether a
gradient can flow from the reward to the generated data — a pathwise adversary
(APT-style) needs one. GBDT/TabPFN regret is not differentiable in the data.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
from torch import Tensor

from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.interfaces.loss import Loss
from tabzz.interfaces.model import Model
from tabzz.interfaces.scoring import ScoringRule
from tabzz.utils.batch_rows import detach_batch


@dataclass
class RewardOut:
    """Per-dataset reward.

    Attributes:
        g: (B,) detached reward; 0 where ``valid`` is False.
        valid: (B,) bool; False marks an unscorable (degenerate) dataset.
    """

    g: Tensor
    valid: Tensor


class Reward(ABC):
    """Scores datasets for the tilt. Subclasses set ``differentiable``."""

    differentiable: bool = False

    @abstractmethod
    def __call__(self, model: Model, batch: SyntheticBatch) -> RewardOut:
        """Score ``batch`` under no_grad. The caller sets the model's mode.

        Args:
            model: The ICL model.
            batch: Batch whose query rows are scored.

        Returns:
            RewardOut with detached g.
        """

    def objective(self, model: Model, batch: SyntheticBatch) -> Tensor:
        """Differentiable per-dataset objective for a pathwise adversary.

        Args:
            model: The ICL model (its params are frozen by the caller).
            batch: A batch whose X/y may carry grad to generator parameters.

        Returns:
            (B,) tensor with grad.

        Raises:
            NotImplementedError: If the reward is not differentiable.
        """
        raise NotImplementedError(f"{type(self).__name__} is not differentiable")

    def observe(self, mean_loss: float) -> None:
        """Receive the batch-mean training loss after each θ step.

        Args:
            mean_loss: Unweighted mean per-dataset loss of the step.
        """


class RegretReward(Reward):
    """g = ℓ_θ − ℓ★ (clamped ≥ 0) against a reference Baseline.

    Args:
        loss_fn: The training scoring rule (scores the model side).
        baseline: Reference floor ℓ★. If it exposes ``last_valid`` after a call,
            invalid datasets get g = 0 (audit F7). If it exposes ``update``
            (ProgressBaseline), ``observe`` drives it (audit F9).
        clamp: Clamp g at 0. Defaults to True.

    Raises:
        TypeError: If the baseline requires a strictly proper loss and
            ``loss_fn`` is not one (D1×D2 composability contract).
    """

    differentiable = False

    def __init__(self, loss_fn: Loss, baseline, clamp: bool = True) -> None:
        if getattr(baseline, "requires_proper_loss", False):
            if not (isinstance(loss_fn, ScoringRule) and loss_fn.is_strictly_proper):
                raise TypeError(
                    f"{type(baseline).__name__} requires a strictly proper scoring "
                    f"rule as loss_fn (D1×D2 composability contract). "
                    f"Got {type(loss_fn).__name__}. "
                    "Use CRPSLoss, or switch to ProgressBaseline for non-proper losses."
                )
        self.loss_fn = loss_fn
        self.baseline = baseline
        self.clamp = clamp

    def __call__(self, model: Model, batch: SyntheticBatch) -> RewardOut:
        """Model loss minus reference loss, per dataset (see class docstring)."""
        b = detach_batch(batch)
        with torch.no_grad():
            ell = self.loss_fn(model.forward_train(b), b).detach()
        ref = self.baseline(b).to(ell.device)
        g = ell - ref
        if self.clamp:
            g = g.clamp(min=0.0)
        valid = getattr(self.baseline, "last_valid", None)
        valid = (
            torch.ones_like(g, dtype=torch.bool) if valid is None else valid.to(g.device).bool()
        )
        g = torch.where(valid, g, torch.zeros_like(g))
        return RewardOut(g=g.detach(), valid=valid)

    def observe(self, mean_loss: float) -> None:
        """Forward the step loss to a progress-style baseline, if any."""
        update = getattr(self.baseline, "update", None)
        if callable(update):
            update(mean_loss)


class RawLossReward(Reward):
    """g = ℓ_θ (no reference). Differentiable in the data — APT's reward.

    Args:
        loss_fn: The scoring rule.
    """

    differentiable = True

    def __init__(self, loss_fn: Loss) -> None:
        self.loss_fn = loss_fn

    def __call__(self, model: Model, batch: SyntheticBatch) -> RewardOut:
        """Raw per-dataset loss under no_grad."""
        b = detach_batch(batch)
        with torch.no_grad():
            g = self.loss_fn(model.forward_train(b), b).detach()
        return RewardOut(g=g, valid=torch.ones_like(g, dtype=torch.bool))

    def objective(self, model: Model, batch: SyntheticBatch) -> Tensor:
        """Per-dataset loss with grad flowing into batch.X / batch.y."""
        return self.loss_fn(model.forward_train(batch), batch)
```

- [ ] **Step 4: Rewrite `tilted_prior.py`.** Replace the file contents with:

```python
from dataclasses import dataclass, field

import torch
from torch import Tensor

from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.interfaces.loss import Loss
from tabzz.interfaces.model import Model
from tabzz.interfaces.prior import Prior
from tabzz.priors.rewards import RegretReward, Reward
from tabzz.priors.tilt import ess_fraction, snis_weights, solve_beta_for_ess
from tabzz.utils.batch_rows import split_query_rows


@dataclass
class WeightedBatch:
    """A sampled batch annotated with its tilt.

    Attributes:
        batch: The batch as sampled (may carry grad to prior params under pathwise).
        weights: (B,) SNIS weights summing to 1, no grad.
        excess: (B,) reward g (0 where invalid).
        loss_batch: Rows the θ loss is computed on (all rows unless cross-fitting).
        score_batch: Rows the reward was computed on.
        valid: (B,) bool mask of scorable datasets.
        beta: Inverse temperature used for ``weights``.
        beta_saturated: True if the ESS target was not reachable within beta_max.
        log_prob: (B,) log p_φ(D) captured right after sampling, or None.
        meta: Extra sampling info, e.g. {"family": name} under a family mixture.
    """

    batch: SyntheticBatch
    weights: Tensor
    excess: Tensor
    loss_batch: SyntheticBatch | None = None
    score_batch: SyntheticBatch | None = None
    valid: Tensor | None = None
    beta: float = 0.0
    beta_saturated: bool = False
    log_prob: Tensor | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.loss_batch is None:
            self.loss_batch = self.batch
        if self.score_batch is None:
            self.score_batch = self.batch
        if self.valid is None:
            self.valid = torch.ones_like(self.excess, dtype=torch.bool)


class TiltedPrior(Prior):
    """Decorator: wraps a base Prior with the SNIS tilt (paper, "Importance Sampling").

    On each sample() call: draw a batch from the base prior, capture its
    log-prob (if the prior has one), optionally split the query rows into
    score/loss halves (cross-fitting, audit F8), score the reward on the score
    half with a stop-grad forward, solve β from *this* batch's g when
    beta_mode == "ess" (audit F13), and return SNIS weights.

    ``TiltedPrior(base, model, baseline, loss_fn, beta)`` (legacy form) is
    shorthand for ``reward=RegretReward(loss_fn, baseline)``.

    Args:
        base: Base prior p_φ(D).
        model: ICL model providing ℓ_θ.
        baseline: Legacy — reference floor (with ``loss_fn``).
        loss_fn: Legacy — training scoring rule (with ``baseline``).
        beta: Fixed inverse temperature (used when beta_mode == "fixed").
        reward: The Reward strategy (preferred over baseline/loss_fn).
        beta_mode: "fixed" or "ess".
        ess_target_frac: Target ESS / B in ESS mode.
        beta_max: Cap for the ESS solver's bracket.
        cross_fit: Score and train on disjoint query rows.

    Raises:
        TypeError: If neither ``reward`` nor ``(baseline, loss_fn)`` is given.
    """

    def __init__(
        self,
        base: Prior,
        model: Model,
        baseline=None,
        loss_fn: Loss | None = None,
        beta: float = 1.0,
        *,
        reward: Reward | None = None,
        beta_mode: str = "fixed",
        ess_target_frac: float = 0.5,
        beta_max: float = 1e4,
        cross_fit: bool = False,
    ) -> None:
        if reward is None:
            if baseline is None or loss_fn is None:
                raise TypeError("TiltedPrior needs reward= or both baseline and loss_fn")
            reward = RegretReward(loss_fn, baseline)
        self.base = base
        self.model = model
        self.reward = reward
        self.baseline = baseline
        self.loss_fn = loss_fn
        self.beta = beta
        self.beta_mode = beta_mode
        self.ess_target_frac = ess_target_frac
        self.beta_max = beta_max
        self.cross_fit = cross_fit

    def sample(self, batch_size: int, *, generator: torch.Generator) -> WeightedBatch:
        """Sample a batch annotated with SNIS weights (see class docstring).

        Args:
            batch_size: Number of datasets.
            generator: Torch RNG (also drives the cross-fit row permutation).

        Returns:
            A WeightedBatch.
        """
        batch = self.base.sample(batch_size, generator=generator)
        try:
            log_prob = self.base.log_prob(batch)
        except NotImplementedError:
            log_prob = None
        meta = {"family": getattr(self.base, "last_family", None)}

        if self.cross_fit:
            score_batch, loss_batch = split_query_rows(batch, generator)
        else:
            score_batch = loss_batch = batch

        # Stop-grad scoring. Save/restore the underlying nn.Module's training
        # flag: TabICLModel is not itself an nn.Module (CLAUDE.md invariant).
        was_training = self.model.module.training
        self.model.eval()
        try:
            out = self.reward(self.model, score_batch)
        finally:
            if was_training:
                self.model.train()

        saturated = False
        if self.beta_mode == "ess":
            g_valid = out.g[out.valid]
            beta = solve_beta_for_ess(g_valid, self.ess_target_frac, beta_max=self.beta_max)
            self.beta = beta
            if g_valid.numel() >= 2 and float(g_valid.max() - g_valid.min()) >= 1e-12:
                saturated = ess_fraction(snis_weights(g_valid, beta)) > self.ess_target_frac + 0.05
        else:
            beta = self.beta
        weights = snis_weights(out.g, beta)
        return WeightedBatch(
            batch=batch,
            weights=weights,
            excess=out.g,
            loss_batch=loss_batch,
            score_batch=score_batch,
            valid=out.valid,
            beta=float(beta),
            beta_saturated=saturated,
            log_prob=log_prob,
            meta=meta,
        )
```

Note: the old `sample` detached the batch internally before scoring. `RegretReward` and `RawLossReward` now detach via `detach_batch`, so a grad-carrying batch is still returned intact.

- [ ] **Step 5: Run the new tests and every test that touches TiltedPrior or the schemes.**

Run: `conda run -n tabzz python -m pytest tests/test_rewards.py tests/test_tilted_prior.py tests/test_scheme.py tests/test_round_scheme.py tests/test_p5_saddle_polish.py tests/test_d1_d2_unification.py -q`
Expected: PASS. The old schemes still read `weighted.batch`, `.weights`, `.excess`, `tilted_prior.baseline` and `.beta`, all of which are preserved.

- [ ] **Step 6: Commit.**

```bash
git add src/tabzz/priors/rewards.py src/tabzz/priors/tilted_prior.py tests/test_rewards.py
git commit -m "feat(tilt): Reward strategies; TiltedPrior cross-fits, solves beta per batch, masks invalid (F0,F8,F9,F13)"
```

### Task 4: Adversary strategies and FamilyMixturePrior (F0, F11, F12-consumer)

**Files:**
- Create: `src/tabzz/training/scheme/adversaries.py`
- Create: `src/tabzz/priors/family_mixture.py`
- Test: `tests/test_adversaries.py`

**Interfaces:**
- Consumes: `WeightedBatch` (Task 3), `reinforce_grad` (`priors/shaping.py`), `kl_from_init`, `entropy_floor`, `clamp_phi` (`priors/hp_guards.py`), `solve_beta_for_ess` (Task 1).
- Produces:
  - `AdversaryContext(model, reward, weighted: list[WeightedBatch], step: int)`.
  - `Adversary(prior)`:
    - class attributes `mode: str` and `within_batch_tilt: bool`;
    - `.prior`;
    - `sample(n, generator)`;
    - `step(ctx) -> dict`, `reset()`, `state_dict() -> dict`.
  - `NoAdversary(prior)`: `within_batch_tilt=False`.
  - `ReweightAdversary(prior)`.
  - `ReinforceHPAdversary(prior, phi_optimizer, guard_cfg)`: mode is `"pathwise"` if `prior.reparam`, else `"reinforce"`.
  - `FamilyMixtureAdversary(prior: FamilyMixturePrior, ema=0.1, ess_target_frac=0.5, beta_max=1e4)`.
  - `guard_penalty(phi, phi_0, guard_cfg, effective_beta) -> tuple[Tensor, Tensor]`.
  - `FamilyMixturePrior(families: dict[str, Prior])`: `.names`, `.logits` (Tensor), `.probs()`, `.last_family`, `.batch_size`. Samples **one family per batch**.

- [ ] **Step 1: Write the failing tests.** Create `tests/test_adversaries.py`:

```python
import torch

from tabzz.config.base import LearnableHPConfig
from tabzz.priors.family_mixture import FamilyMixturePrior
from tabzz.priors.tilted_prior import WeightedBatch
from tabzz.training.scheme.adversaries import (
    AdversaryContext,
    FamilyMixtureAdversary,
    NoAdversary,
    ReinforceHPAdversary,
    ReweightAdversary,
)
from tests.helpers import RegressionMockPrior


def _wb(g, valid=None, log_prob=None, family=None):
    b = RegressionMockPrior(batch_size=len(g)).sample(len(g), generator=torch.Generator().manual_seed(0))
    g = torch.tensor(g, dtype=torch.float32)
    return WeightedBatch(
        batch=b, weights=torch.full_like(g, 1 / len(g)), excess=g,
        valid=None if valid is None else torch.tensor(valid), log_prob=log_prob,
        meta={"family": family},
    )


def test_no_and_reweight_modes():
    p = RegressionMockPrior()
    assert NoAdversary(p).mode == "closed_form" and not NoAdversary(p).within_batch_tilt
    assert ReweightAdversary(p).within_batch_tilt
    assert NoAdversary(p).step(AdversaryContext(None, None, [], 0)) == {}


class _PhiPrior(torch.nn.Module):
    """Minimal learnable prior: phi dict + phi_0 + reparam flag."""

    def __init__(self):
        super().__init__()
        self.phi = torch.nn.ParameterDict({"a_logits": torch.nn.Parameter(torch.zeros(3))})
        self.phi_0 = {"a_logits": torch.zeros(3)}
        self.reparam = False
        self.batch_size = 4

    def sample(self, n, *, generator):
        return RegressionMockPrior(batch_size=n).sample(n, generator=generator)

    def log_prob(self, batch):
        return torch.log_softmax(self.phi["a_logits"], 0)[:1].expand(4)


def test_reinforce_moves_phi_toward_high_g():
    prior = _PhiPrior()
    opt = torch.optim.Adam(prior.parameters(), lr=0.1, weight_decay=0.0)
    adv = ReinforceHPAdversary(prior, opt, LearnableHPConfig(entropy_weight=0.0))
    assert adv.mode == "reinforce"
    lp = torch.log_softmax(prior.phi["a_logits"], 0)[torch.tensor([0, 0, 1, 1])]
    wb = _wb([1.0, 1.0, 0.0, 0.0], log_prob=lp)
    wb.beta = 1.0
    adv.step(AdversaryContext(None, None, [wb], 0))
    assert prior.phi["a_logits"][0] > prior.phi["a_logits"][1]


def test_reinforce_all_invalid_is_noop():
    prior = _PhiPrior()
    before = prior.phi["a_logits"].detach().clone()
    opt = torch.optim.Adam(prior.parameters(), lr=0.1, weight_decay=0.0)
    adv = ReinforceHPAdversary(prior, opt, LearnableHPConfig(entropy_weight=0.0))
    lp = torch.log_softmax(prior.phi["a_logits"], 0)[torch.tensor([0, 1, 2, 0])]
    wb = _wb([0.0, 0.0, 0.0, 0.0], valid=[False] * 4, log_prob=lp)
    m = adv.step(AdversaryContext(None, None, [wb], 0))
    assert torch.equal(prior.phi["a_logits"].detach(), before)
    assert m["n_valid"] == 0


def test_family_adversary_upweights_high_regret_family():
    fams = {"a": RegressionMockPrior(batch_size=4), "b": RegressionMockPrior(batch_size=4)}
    prior = FamilyMixturePrior(fams)
    adv = FamilyMixtureAdversary(prior, ema=1.0, ess_target_frac=0.9)
    adv.step(AdversaryContext(None, None, [_wb([0.5] * 4, family="a"), _wb([0.0, 0.1, 0.0, 0.1], family="b")], 0))
    p = prior.probs()
    assert p[prior.names.index("a")] > p[prior.names.index("b")]


def test_family_adversary_unseen_family_finite():
    fams = {n: RegressionMockPrior(batch_size=4) for n in ("a", "b", "c")}
    prior = FamilyMixturePrior(fams)
    adv = FamilyMixtureAdversary(prior)
    adv.step(AdversaryContext(None, None, [_wb([0.5] * 4, family="a")], 0))
    assert torch.isfinite(prior.probs()).all()
    adv.reset()
    assert torch.allclose(prior.probs(), torch.full((3,), 1 / 3))


def test_family_prior_samples_one_family_per_batch():
    fams = {"a": RegressionMockPrior(batch_size=2), "b": RegressionMockPrior(batch_size=2)}
    prior = FamilyMixturePrior(fams)
    prior.logits = torch.tensor([10.0, -10.0])
    prior.sample(2, generator=torch.Generator().manual_seed(0))
    assert prior.last_family == "a" and fams["a"].calls == 1 and fams["b"].calls == 0
```

- [ ] **Step 2: Run the tests and confirm they fail.**

Run: `conda run -n tabzz python -m pytest tests/test_adversaries.py -q`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `family_mixture.py`.** Create `src/tabzz/priors/family_mixture.py`:

```python
"""Mixture over generator families, one family per batch (spec F0 reshape_family).

Sampling a whole batch from one family keeps every batch shape-homogeneous
(shared T, train size, feature padding) — mixing families inside a batch would
need cross-family padding. The FamilyMixtureAdversary sets ``logits``.
"""

import torch
from torch import Tensor

from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.interfaces.prior import Prior


class FamilyMixturePrior(Prior):
    """Sample each batch from one family drawn with probabilities softmax(logits).

    Args:
        families: Mapping family name -> Prior. Order defines ``names``.

    Raises:
        ValueError: If ``families`` is empty.
    """

    def __init__(self, families: dict[str, Prior]) -> None:
        if not families:
            raise ValueError("FamilyMixturePrior needs at least one family")
        self.families = families
        self.names = list(families)
        self.logits: Tensor = torch.zeros(len(self.names))
        self.last_family: str | None = None
        first = families[self.names[0]]
        self.batch_size = getattr(first, "batch_size", 16)

    def probs(self) -> Tensor:
        """Current family probabilities, shape (K,)."""
        return torch.softmax(self.logits.detach().float(), dim=0)

    def sample(self, batch_size: int, *, generator: torch.Generator) -> SyntheticBatch:
        """Draw a family, then a batch from it.

        Args:
            batch_size: Datasets per batch.
            generator: Torch RNG.

        Returns:
            The family's SyntheticBatch; ``last_family`` records the family.
        """
        k = int(torch.multinomial(self.probs(), 1, generator=generator).item())
        self.last_family = self.names[k]
        return self.families[self.last_family].sample(batch_size, generator=generator)
```

- [ ] **Step 4: Implement `adversaries.py`.** Create `src/tabzz/training/scheme/adversaries.py`:

```python
"""Adversary strategies (spec F0): how the prior responds to the reward.

``mode`` declares the learning signal and fixes what the loop must do:
  - "closed_form": update from detached g at refresh time (none, reweight, family).
  - "reinforce": score-function update of φ at refresh time, using the log-probs
    captured when each batch was sampled (same φ, so the graph is fresh).
  - "pathwise": gradient ascent through the generated data, every step, on a
    graph-attached batch with θ frozen (APT-style; needs a differentiable reward).
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from tabzz.config.base import LearnableHPConfig
from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.interfaces.model import Model
from tabzz.interfaces.prior import Prior
from tabzz.priors.family_mixture import FamilyMixturePrior
from tabzz.priors.rewards import Reward
from tabzz.priors.shaping import reinforce_grad
from tabzz.priors.tilt import solve_beta_for_ess
from tabzz.priors.tilted_prior import WeightedBatch


@dataclass
class AdversaryContext:
    """What an adversary sees at its update.

    Attributes:
        model: The ICL model (its trainable params are frozen during the step).
        reward: The scheme's Reward (pathwise adversaries call ``objective``).
        weighted: Batches scored at this refresh (pathwise: the current batch).
        step: Global θ-step counter.
    """

    model: Model | None
    reward: Reward | None
    weighted: list[WeightedBatch]
    step: int


class Adversary:
    """Base adversary: controls ``prior`` and updates it from rewards.

    Args:
        prior: The Prior this adversary controls (sampled by the scheme).
    """

    mode: str = "closed_form"
    within_batch_tilt: bool = True

    def __init__(self, prior: Prior) -> None:
        self.prior = prior

    def sample(self, n: int, generator: torch.Generator) -> SyntheticBatch:
        """Draw a batch from the controlled prior."""
        return self.prior.sample(n, generator=generator)

    def step(self, ctx: AdversaryContext) -> dict:
        """Update the prior. Default: no update.

        Args:
            ctx: The adversary context.

        Returns:
            Metrics dict (may be empty).
        """
        return {}

    def reset(self) -> None:
        """Reinitialize adversary state (APT-style resets). Default: no-op."""

    def state_dict(self) -> dict:
        """Serializable state. Default: empty."""
        return {}


class NoAdversary(Adversary):
    """Uniform training: no within-batch tilt, prior never changes."""

    within_batch_tilt = False


class ReweightAdversary(Adversary):
    """Within-batch SNIS tilt only; the prior (φ) is frozen (old 'round')."""


def guard_penalty(
    phi, phi_0, guard_cfg: LearnableHPConfig, effective_beta: float
) -> tuple[Tensor, Tensor]:
    """Trust-region penalty for the φ update: (kl_scale/β)·KL + entropy floor.

    β is floored at 1e-3: at β → 0 the tilt is uniform and the trust region
    should pin φ, not divide by zero.

    Args:
        phi: Current prior meta-parameters.
        phi_0: Initial meta-parameters.
        guard_cfg: LearnableHPConfig with kl_scale, entropy_weight, min_entropy.
        effective_beta: The tilt temperature.

    Returns:
        (penalty, kl) scalars.
    """
    from tabzz.priors.hp_guards import entropy_floor, kl_from_init

    kl = kl_from_init(phi, phi_0)
    ent = entropy_floor(phi, guard_cfg.min_entropy)
    penalty = (guard_cfg.kl_scale / max(effective_beta, 1e-3)) * kl + guard_cfg.entropy_weight * ent
    return penalty, kl


class ReinforceHPAdversary(Adversary):
    """REINFORCE on the learnable prior's HP meta-parameters φ (old 'saddle').

    With ``prior.reparam`` it is a pathwise adversary: the reparam'd HPs get a
    pathwise gradient from ``reward.objective`` in addition to REINFORCE.

    Args:
        prior: A LearnableHPPrior-like object with ``phi``, ``phi_0``, ``reparam``.
        phi_optimizer: Optimizer over ``prior.parameters()`` (Adam, weight_decay=0 — F11).
        guard_cfg: Trust-region settings.
    """

    def __init__(self, prior, phi_optimizer: torch.optim.Optimizer, guard_cfg: LearnableHPConfig) -> None:
        super().__init__(prior)
        self.phi_optimizer = phi_optimizer
        self.guard_cfg = guard_cfg
        self.mode = "pathwise" if getattr(prior, "reparam", False) else "reinforce"

    def step(self, ctx: AdversaryContext) -> dict:
        """One φ update from the batches in ``ctx`` (valid datasets only)."""
        lps, gs, betas = [], [], []
        for wb in ctx.weighted:
            if wb.log_prob is None:
                raise RuntimeError("ReinforceHPAdversary needs log_prob captured at sampling")
            lps.append(wb.log_prob[wb.valid.to(wb.log_prob.device)])
            gs.append(wb.excess[wb.valid].to(wb.log_prob.device))
            betas.append(wb.beta)
        log_probs = torch.cat(lps)
        g = torch.cat(gs)
        n_valid = int(g.numel())
        beta = sum(betas) / len(betas) if betas else 0.0

        self.phi_optimizer.zero_grad(set_to_none=True)
        phi_loss = torch.zeros((), device=log_probs.device)
        if n_valid >= 2:
            phi_loss = phi_loss - reinforce_grad(log_probs, g).mean()
        penalty, kl = guard_penalty(self.prior.phi, self.prior.phi_0, self.guard_cfg, beta)
        if self.mode == "pathwise":
            obj = ctx.reward.objective(ctx.model, ctx.weighted[-1].batch)
            phi_loss = phi_loss - obj.mean()
        if n_valid >= 2 or self.mode == "pathwise":
            (phi_loss + penalty.squeeze()).backward()
            self.phi_optimizer.step()
            from tabzz.priors.hp_guards import clamp_phi

            clamp_phi(self.prior.phi)
        return {"kl_phi": float(kl.item()), "n_valid": n_valid}

    def reset(self) -> None:
        """Restore φ to φ₀."""
        with torch.no_grad():
            for k, v in self.prior.phi_0.items():
                self.prior.phi[k].copy_(v)

    def state_dict(self) -> dict:
        """φ values."""
        return {k: v.detach().clone() for k, v in self.prior.phi.items()}


class FamilyMixtureAdversary(Adversary):
    """Exponential weights over generator families (Phase-3 headline interface).

    Keeps an EMA ḡ_k of the mean valid reward per family and sets
    π_k ∝ exp(β·ḡ_k) with β chosen by the ESS rule over families. Families not
    yet sampled take the mean of the seen ḡ.

    Args:
        prior: The FamilyMixturePrior to steer.
        ema: EMA weight on the newest family mean (1.0 = no smoothing).
        ess_target_frac: ESS/K target for the family distribution.
        beta_max: Cap for the β solver.
    """

    within_batch_tilt = False

    def __init__(
        self, prior: FamilyMixturePrior, ema: float = 0.1, ess_target_frac: float = 0.5, beta_max: float = 1e4
    ) -> None:
        super().__init__(prior)
        self.ema = ema
        self.ess_target_frac = ess_target_frac
        self.beta_max = beta_max
        self.gbar: dict[str, float] = {}

    def step(self, ctx: AdversaryContext) -> dict:
        """Update ḡ per family from this refresh's batches and reset the logits."""
        for wb in ctx.weighted:
            fam = wb.meta.get("family")
            if fam is None or not bool(wb.valid.any()):
                continue
            m = float(wb.excess[wb.valid].mean().item())
            self.gbar[fam] = m if fam not in self.gbar else (1 - self.ema) * self.gbar[fam] + self.ema * m
        if not self.gbar:
            return {}
        fill = sum(self.gbar.values()) / len(self.gbar)
        g = torch.tensor([self.gbar.get(n, fill) for n in self.prior.names], dtype=torch.float32)
        beta = solve_beta_for_ess(g, self.ess_target_frac, beta_max=self.beta_max)
        self.prior.logits = beta * g
        probs = self.prior.probs()
        return {"family_beta": beta, **{f"pi_{n}": float(p) for n, p in zip(self.prior.names, probs, strict=True)}}

    def reset(self) -> None:
        """Forget ḡ and return to the uniform mixture."""
        self.gbar = {}
        self.prior.logits = torch.zeros(len(self.prior.names))

    def state_dict(self) -> dict:
        """ḡ and logits."""
        return {"gbar": dict(self.gbar), "logits": self.prior.logits.clone()}
```

- [ ] **Step 5: Run the tests and confirm they pass.**

Run: `conda run -n tabzz python -m pytest tests/test_adversaries.py -q`
Expected: PASS.

- [ ] **Step 6: Commit.**

```bash
git add src/tabzz/training/scheme/adversaries.py src/tabzz/priors/family_mixture.py tests/test_adversaries.py
git commit -m "feat(scheme): Adversary strategies (none/reweight/reinforce/family) + FamilyMixturePrior (F0)"
```

### Task 5: Anchors (F3)

**Files:**
- Create: `src/tabzz/training/scheme/anchors.py`
- Test: `tests/test_anchors.py`

**Interfaces:**
- Produces:
  - `Anchor` ABC with `penalty(model, batch) -> Tensor` (scalar with grad) and `refresh(model) -> None`.
  - `L2SPAnchor(model, gamma)`.
  - `DistillAnchor(model, gamma)`.
- Deviation to record: the spec names the paper's d_C². `DistillAnchor` uses the squared 2-Wasserstein distance between quantile functions, mean over τ of (q_θ − q₀)². It is cheap and differentiable, and its minimizer is the same (q_θ = q₀). Record this in `docs/design/...` §3 F3 in Step 5.

- [ ] **Step 1: Write the failing tests.** Create `tests/test_anchors.py`:

```python
import torch

from tabzz.losses.registry import make_loss
from tabzz.training.scheme.anchors import DistillAnchor, L2SPAnchor
from tests.helpers import RegressionMockPrior, tiny_regression_model


def _drift(model, ref):
    return sum(((p - r) ** 2).sum() for p, r in zip(model.trainable_parameters(), ref, strict=True))


def _train(anchor_gamma: float, kind: str) -> float:
    torch.manual_seed(0)
    model = tiny_regression_model()
    ref = [p.detach().clone() for p in model.trainable_parameters()]
    anchor = (L2SPAnchor if kind == "l2sp" else DistillAnchor)(model, anchor_gamma)
    opt = torch.optim.SGD(model.trainable_parameters(), lr=0.05)
    loss_fn = make_loss("crps", num_quantiles=999)
    g = torch.Generator().manual_seed(0)
    prior = RegressionMockPrior(batch_size=2)
    for _ in range(5):
        b = prior.sample(2, generator=g)
        opt.zero_grad()
        (loss_fn(model.forward_train(b), b).mean() + anchor.penalty(model, b)).backward()
        opt.step()
    return float(_drift(model, ref))


def test_l2sp_reduces_drift():
    assert _train(10.0, "l2sp") < _train(0.0, "l2sp")


def test_distill_reduces_drift():
    assert _train(50.0, "distill") < _train(0.0, "distill")


def test_penalty_zero_at_reference():
    model = tiny_regression_model()
    b = RegressionMockPrior().sample(2, generator=torch.Generator().manual_seed(0))
    assert float(L2SPAnchor(model, 1.0).penalty(model, b)) == 0.0
    assert float(DistillAnchor(model, 1.0).penalty(model, b)) < 1e-10


def test_refresh_resnapshots():
    model = tiny_regression_model()
    a = L2SPAnchor(model, 1.0)
    with torch.no_grad():
        for p in model.trainable_parameters():
            p.add_(0.1)
    b = RegressionMockPrior().sample(2, generator=torch.Generator().manual_seed(0))
    assert float(a.penalty(model, b)) > 0
    a.refresh(model)
    assert float(a.penalty(model, b)) == 0.0
```

- [ ] **Step 2: Run the tests and confirm they fail.**

Run: `conda run -n tabzz python -m pytest tests/test_anchors.py -q`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement.** Create `src/tabzz/training/scheme/anchors.py`:

```python
"""Anti-forgetting anchors toward a reference model θ₀ (audit F3).

L2SP follows Real-TabPFN (penalize ‖θ − θ₀‖²). DistillAnchor penalizes the
squared 2-Wasserstein distance between the model's and θ₀'s predictive
quantile functions — a cheap, differentiable stand-in for the paper's Cramér
distance with the same minimizer (identical predictive distributions).
"""

import copy
from abc import ABC, abstractmethod

import torch
from torch import Tensor

from tabzz.interfaces.dataset import SyntheticBatch


class Anchor(ABC):
    """Penalty pulling the model toward a snapshot θ₀."""

    @abstractmethod
    def penalty(self, model, batch: SyntheticBatch) -> Tensor:
        """Scalar penalty with grad w.r.t. the model's trainable params.

        Args:
            model: The ICL model being trained.
            batch: The (detached) training batch.

        Returns:
            Scalar tensor.
        """

    @abstractmethod
    def refresh(self, model) -> None:
        """Re-snapshot θ₀ from the current model.

        Args:
            model: The ICL model.
        """


class L2SPAnchor(Anchor):
    """γ·Σ‖θ − θ₀‖² over trainable parameters.

    Args:
        model: The ICL model (snapshot taken now).
        gamma: Penalty weight.
    """

    def __init__(self, model, gamma: float) -> None:
        self.gamma = gamma
        self.refresh(model)

    def refresh(self, model) -> None:
        """Snapshot the trainable parameters."""
        self.ref = [p.detach().clone() for p in model.trainable_parameters()]

    def penalty(self, model, batch: SyntheticBatch) -> Tensor:
        """γ·Σ‖θ − θ₀‖²."""
        params = list(model.trainable_parameters())
        total = sum(((p - r) ** 2).sum() for p, r in zip(params, self.ref, strict=True))
        return self.gamma * total


class DistillAnchor(Anchor):
    """γ·mean over datasets/rows/τ of (q_θ − q_θ₀)² on the training batch.

    Args:
        model: The ICL model (a frozen deep copy is taken now).
        gamma: Penalty weight.
    """

    def __init__(self, model, gamma: float) -> None:
        self.gamma = gamma
        self.refresh(model)

    def refresh(self, model) -> None:
        """Deep-copy the module as the frozen reference."""
        ref = copy.copy(model)
        ref.module = copy.deepcopy(model.module)
        for p in ref.module.parameters():
            p.requires_grad = False
        self.ref = ref

    def penalty(self, model, batch: SyntheticBatch) -> Tensor:
        """γ·mean((q_θ − q₀)²)."""
        with torch.no_grad():
            q0 = self.ref.forward_train(batch)
        q = model.forward_train(batch)
        return self.gamma * ((q - q0) ** 2).mean()
```

- [ ] **Step 4: Run the tests and confirm they pass.**

Run: `conda run -n tabzz python -m pytest tests/test_anchors.py -q`
Expected: PASS.

- [ ] **Step 5: Record the deviation in the spec and commit.** In `docs/design/2026-09-24-d1-audit-and-reset-design.md`, add this sub-bullet under F3's `distill` bullet: `- Implemented as squared 2-Wasserstein between quantile functions (same minimizer as d_C², cheap); see anchors.py.`

```bash
git add src/tabzz/training/scheme/anchors.py tests/test_anchors.py docs/design/2026-09-24-d1-audit-and-reset-design.md
git commit -m "feat(scheme): L2SP and quantile-distillation anchors (F3)"
```

### Task 6: The unified TrainingScheme loop (F0, F1, F9, F10, F13)

**Files:**
- Modify: `src/tabzz/config/base.py` (add `SchemeConfig` after `RoundConfig`)
- Create: `src/tabzz/training/scheme/unified.py`
- Test: `tests/test_unified_scheme.py`

**Interfaces:**
- Consumes: Tasks 1–5.
- Produces:
  - `SchemeConfig` (fields below).
  - `validate_combination(adversary, reward, cfg) -> None`, which raises `ValueError`.
  - `TrainingScheme(model, adversary, reward, loss_fn, optimizer, cfg, anchor=None, grad_clip=1.0)` with:
    - `.step(generator) -> dict`, whose metrics keys are `loss, mean_excess, beta, beta_saturated, ess_frac, valid_frac, refreshed`, plus adversary metrics;
    - attributes `.optimizer`, `.tilted`.

- [ ] **Step 1: Add `SchemeConfig`.** Append to `src/tabzz/config/base.py` after `RoundConfig`:

```python
_ADVERSARIES = ("none", "reweight", "reshape_hp", "reshape_family")


@dataclass
class SchemeConfig:
    """Unified training scheme settings (spec F0): three independent axes + loop knobs.

    Attributes:
        init: "scratch" | "released" — starting weights.
        data: "synthetic" | "real".
        adversary: "none" | "reweight" | "reshape_hp" | "reshape_family".
        reward_refresh_every: Fresh batches scored per refresh with a frozen θ
            snapshot; each trains exactly once (audit F1). Forced to 1 for pathwise.
        beta_mode: "ess" (default) | "fixed".
        beta: Inverse temperature when beta_mode == "fixed".
        ess_target_frac: Target ESS / B.
        beta_max: Cap for the ESS β solver.
        weighting: "loss" (weighted mean) | "resample" (draw ∝ w, plain mean).
        cross_fit: Score reward and loss on disjoint query rows (audit F8).
        anchor: "none" | "l2sp" | "distill".
        gamma: Anchor weight.
        anchor_refresh_every: Re-snapshot θ₀ every N steps (0 = never).
        adversary_reset_every: Adversary.reset() every N steps (0 = never; APT-style).
        family_ema: EMA weight for FamilyMixtureAdversary.
    """

    init: str = "released"
    data: str = "synthetic"
    adversary: str = "reweight"
    reward_refresh_every: int = 8
    beta_mode: str = "ess"
    beta: float = 1.0
    ess_target_frac: float = 0.5
    beta_max: float = 1e4
    weighting: str = "loss"
    cross_fit: bool = True
    anchor: str = "none"
    gamma: float = 0.0
    anchor_refresh_every: int = 0
    adversary_reset_every: int = 0
    family_ema: float = 0.1

    def __post_init__(self) -> None:
        checks = {
            "init": ("scratch", "released"),
            "data": ("synthetic", "real"),
            "adversary": _ADVERSARIES,
            "beta_mode": ("ess", "fixed"),
            "weighting": ("loss", "resample"),
            "anchor": ("none", "l2sp", "distill"),
        }
        for name, allowed in checks.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"SchemeConfig.{name}={getattr(self, name)!r}; allowed: {allowed}")
        if self.reward_refresh_every < 1:
            raise ValueError("reward_refresh_every must be >= 1")
```

- [ ] **Step 2: Write the failing tests.** Create `tests/test_unified_scheme.py`:

```python
import pytest
import torch

from tabzz.config.base import LearnableHPConfig, SchemeConfig
from tabzz.losses.registry import make_loss
from tabzz.priors.baselines import OracleBaseline, ProgressBaseline
from tabzz.priors.rewards import RegretReward
from tabzz.training.scheme.adversaries import NoAdversary, ReinforceHPAdversary, ReweightAdversary
from tabzz.training.scheme.unified import TrainingScheme
from tests.helpers import RegressionMockPrior, tiny_regression_model


def _scheme(adversary_cls=ReweightAdversary, prior=None, baseline=None, **cfg_kw):
    torch.manual_seed(0)
    model = tiny_regression_model()
    loss_fn = make_loss("crps", num_quantiles=999)
    prior = prior or RegressionMockPrior(batch_size=4)
    reward = RegretReward(loss_fn, baseline or OracleBaseline(loss_fn))
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=1e-3, weight_decay=0.0)
    cfg = SchemeConfig(init="scratch", **cfg_kw)
    return TrainingScheme(model, adversary_cls(prior), reward, loss_fn, opt, cfg)


def test_each_batch_trains_exactly_once():
    """F1: k batches are scored per refresh, each trains once; no reuse."""
    prior = RegressionMockPrior(batch_size=4)
    s = _scheme(prior=prior, reward_refresh_every=3)
    g = torch.Generator().manual_seed(0)
    seen = []
    for _ in range(6):
        m = s.step(g)
        seen.append(m["refreshed"])
    assert prior.calls == 6
    assert seen == [True, False, False, True, False, False]


def test_none_adversary_uniform_weights():
    s = _scheme(adversary_cls=NoAdversary)
    s.step(torch.Generator().manual_seed(0))
    assert s._last.weights.allclose(torch.full((4,), 0.25))


def test_resample_weighting_runs():
    s = _scheme(weighting="resample")
    m = s.step(torch.Generator().manual_seed(0))
    assert torch.isfinite(torch.tensor(m["loss"]))


def test_scheme_reports_beta_saturation():
    m = _scheme().step(torch.Generator().manual_seed(0))
    for k in ("loss", "mean_excess", "beta", "beta_saturated", "ess_frac", "valid_frac", "refreshed"):
        assert k in m


def test_scheme_all_invalid_batch_trains():
    """Review focus 1: every dataset unscorable -> uniform weights, finite loss."""

    class AllInvalid(OracleBaseline):
        def __call__(self, batch):
            out = super().__call__(batch)
            self.last_valid = torch.zeros(out.shape[0], dtype=torch.bool)
            return out

    loss_fn = make_loss("crps", num_quantiles=999)
    s = _scheme(baseline=AllInvalid(loss_fn))
    m = s.step(torch.Generator().manual_seed(0))
    assert m["valid_frac"] == 0.0 and torch.isfinite(torch.tensor(m["loss"]))
    assert s._last.weights.allclose(torch.full((4,), 0.25))


def test_progress_baseline_is_driven():
    """F9: ProgressBaseline gets update() every step via Reward.observe."""
    loss_fn = make_loss("crps", num_quantiles=999)
    base = ProgressBaseline()
    s = _scheme(baseline=base)
    s.step(torch.Generator().manual_seed(0))
    assert base._ema is not None


class _LearnablePhiPrior(RegressionMockPrior, torch.nn.Module):
    def __init__(self):
        torch.nn.Module.__init__(self)  # Module first: its __setattr__ needs _parameters
        RegressionMockPrior.__init__(self, batch_size=4)
        self.phi = torch.nn.ParameterDict({"a_logits": torch.nn.Parameter(torch.zeros(3))})
        self.phi_0 = {"a_logits": torch.zeros(3)}
        self.reparam = False

    def log_prob(self, batch):
        idx = torch.randint(0, 3, (batch.X.shape[0],))
        return torch.log_softmax(self.phi["a_logits"], 0)[idx]


def test_reshape_hp_phi_moves_only_on_refresh():
    """Review focus 5: φ steps only at refresh (fresh log-prob graphs)."""
    prior = _LearnablePhiPrior()
    opt_phi = torch.optim.Adam(prior.parameters(), lr=0.05, weight_decay=0.0)

    def make_adv(p):
        return ReinforceHPAdversary(p, opt_phi, LearnableHPConfig(entropy_weight=0.0))

    s = _scheme(adversary_cls=make_adv, prior=prior, reward_refresh_every=3, cross_fit=False)
    g = torch.Generator().manual_seed(0)
    snaps = []
    for _ in range(6):
        s.step(g)
        snaps.append(prior.phi["a_logits"].detach().clone())
    assert torch.equal(snaps[0], snaps[1]) and torch.equal(snaps[1], snaps[2])
    assert torch.equal(snaps[3], snaps[4]) and torch.equal(snaps[4], snaps[5])


def test_theta_frozen_during_refresh_adversary_step():
    prior = _LearnablePhiPrior()
    opt_phi = torch.optim.Adam(prior.parameters(), lr=0.05, weight_decay=0.0)
    seen = {}

    class Spy(ReinforceHPAdversary):
        def step(self, ctx):
            seen["frozen"] = all(not p.requires_grad for p in ctx.model.trainable_parameters_all())
            return super().step(ctx)

    s = _scheme(adversary_cls=lambda p: Spy(p, opt_phi, LearnableHPConfig(entropy_weight=0.0)),
                prior=prior, cross_fit=False)
    s.model.trainable_parameters_all = lambda: list(s._theta_params)
    s.step(torch.Generator().manual_seed(0))
    assert seen["frozen"] is True
    assert all(p.requires_grad for p in s._theta_params)


def test_cross_fit_requires_two_query_rows():
    s = _scheme(prior=RegressionMockPrior(batch_size=4, seq_len=32, train_frac=0.97))
    with pytest.raises(ValueError, match="query rows"):
        s.step(torch.Generator().manual_seed(0))
```

- [ ] **Step 3: Run the tests and confirm they fail.**

Run: `conda run -n tabzz python -m pytest tests/test_unified_scheme.py -q`
Expected: FAIL with `ModuleNotFoundError: tabzz.training.scheme.unified`.

- [ ] **Step 4: Implement.** Create `src/tabzz/training/scheme/unified.py`:

```python
"""One training loop for every D1 arm (spec F0).

Per step: if the queue of pre-scored batches is empty, sample
``reward_refresh_every`` fresh batches, score each with the current θ
(frozen snapshot) and run the adversary's refresh-time update. Then pop one
batch, take one θ step on its (detached) loss rows, and — for a pathwise
adversary — run the adversary on the graph-attached batch with θ frozen.
Each batch trains exactly once (audit F1).
"""

from contextlib import contextmanager

import torch
import torch.nn as nn

from tabzz.config.base import SchemeConfig
from tabzz.interfaces.loss import Loss
from tabzz.interfaces.prior import Prior
from tabzz.priors.rewards import Reward
from tabzz.priors.tilt import ess_fraction
from tabzz.priors.tilted_prior import TiltedPrior, WeightedBatch
from tabzz.training.reweight import reweight_loss
from tabzz.training.scheme.adversaries import Adversary, AdversaryContext
from tabzz.training.scheme.anchors import Anchor
from tabzz.utils.batch_rows import detach_batch


def validate_combination(adversary: Adversary, reward: Reward, cfg: SchemeConfig) -> None:
    """Reject adversary/reward/config combinations that cannot work.

    Args:
        adversary: The adversary strategy.
        reward: The reward strategy.
        cfg: Scheme settings.

    Raises:
        ValueError: pathwise without a differentiable reward (generalizes audit
            F10), or reinforce on a prior without log_prob.
    """
    if adversary.mode == "pathwise" and not reward.differentiable:
        raise ValueError(
            f"{type(adversary).__name__} is pathwise but {type(reward).__name__} is not "
            "differentiable (GBDT/TabPFN regret has no gradient w.r.t. generated data). "
            "Use a differentiable reward (e.g. RawLossReward)."
        )
    if adversary.mode == "reinforce" and type(adversary.prior).log_prob is Prior.log_prob:
        raise ValueError(f"{type(adversary.prior).__name__} has no log_prob; REINFORCE needs one")


@contextmanager
def _frozen(params: list[nn.Parameter]):
    """Temporarily set requires_grad=False on ``params``."""
    flags = [p.requires_grad for p in params]
    for p in params:
        p.requires_grad = False
    try:
        yield
    finally:
        for p, f in zip(params, flags, strict=True):
            p.requires_grad = f


class TrainingScheme:
    """The unified D1 loop (see module docstring).

    Args:
        model: ICL model.
        adversary: Adversary strategy (owns the prior).
        reward: Reward strategy.
        loss_fn: Training scoring rule, (B,) unreduced.
        optimizer: θ optimizer over ``model.trainable_parameters()``.
        cfg: SchemeConfig.
        anchor: Optional anti-forgetting anchor.
        grad_clip: Max θ gradient norm.

    Raises:
        ValueError: From ``validate_combination``.
    """

    def __init__(
        self,
        model,
        adversary: Adversary,
        reward: Reward,
        loss_fn: Loss,
        optimizer: torch.optim.Optimizer,
        cfg: SchemeConfig,
        anchor: Anchor | None = None,
        grad_clip: float = 1.0,
    ) -> None:
        validate_combination(adversary, reward, cfg)
        self.model = model
        self.adversary = adversary
        self.reward = reward
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.cfg = cfg
        self.anchor = anchor
        self.grad_clip = grad_clip
        tilt = adversary.within_batch_tilt
        self.tilted = TiltedPrior(
            adversary.prior,
            model,
            reward=reward,
            beta=cfg.beta if tilt else 0.0,
            beta_mode=cfg.beta_mode if tilt else "fixed",
            ess_target_frac=cfg.ess_target_frac,
            beta_max=cfg.beta_max,
            cross_fit=cfg.cross_fit,
        )
        self._theta_params = list(model.trainable_parameters())
        self._queue: list[WeightedBatch] = []
        self._last: WeightedBatch | None = None
        self._step = 0

    @property
    def batch_size(self) -> int:
        """Datasets per batch, read from the controlled prior."""
        return int(getattr(self.adversary.prior, "batch_size"))

    def _refresh(self, generator: torch.Generator) -> dict:
        k = 1 if self.adversary.mode == "pathwise" else self.cfg.reward_refresh_every
        self._queue = [self.tilted.sample(self.batch_size, generator=generator) for _ in range(k)]
        if self.adversary.mode == "pathwise":
            return {}
        with _frozen(self._theta_params):
            return self.adversary.step(AdversaryContext(self.model, self.reward, list(self._queue), self._step))

    def _aggregate(self, per_loss: torch.Tensor, weights: torch.Tensor, generator: torch.Generator):
        if self.cfg.weighting == "resample":
            idx = torch.multinomial(weights.detach().cpu().float(), per_loss.shape[0], replacement=True, generator=generator)
            return per_loss[idx.to(per_loss.device)].mean()
        return reweight_loss(per_loss, weights)

    def step(self, generator: torch.Generator) -> dict:
        """One θ step (plus refresh/adversary work when due).

        Args:
            generator: Torch RNG for sampling, cross-fitting and resampling.

        Returns:
            Metrics dict.
        """
        refreshed = not self._queue
        adv_metrics = self._refresh(generator) if refreshed else {}
        wb = self._queue.pop(0)
        self._last = wb

        theta_batch = detach_batch(wb.loss_batch)
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        per_loss = self.loss_fn(self.model.forward_train(theta_batch), theta_batch)
        loss = self._aggregate(per_loss, wb.weights, generator)
        total = loss
        anchor_val = 0.0
        if self.anchor is not None:
            pen = self.anchor.penalty(self.model, theta_batch)
            anchor_val = float(pen.item())
            total = total + pen
        total.backward()
        nn.utils.clip_grad_norm_(self._theta_params, self.grad_clip)
        self.optimizer.step()
        self.reward.observe(float(per_loss.detach().mean().item()))

        if self.adversary.mode == "pathwise":
            with _frozen(self._theta_params):
                adv_metrics = self.adversary.step(AdversaryContext(self.model, self.reward, [wb], self._step))

        self._step += 1
        if self.cfg.adversary_reset_every and self._step % self.cfg.adversary_reset_every == 0:
            self.adversary.reset()
        if self.anchor is not None and self.cfg.anchor_refresh_every and self._step % self.cfg.anchor_refresh_every == 0:
            self.anchor.refresh(self.model)

        return {
            "loss": float(loss.item()),
            "mean_excess": float(wb.excess.mean().item()),
            "beta": wb.beta,
            "beta_saturated": wb.beta_saturated,
            "ess_frac": ess_fraction(wb.weights),
            "valid_frac": float(wb.valid.float().mean().item()),
            "anchor": anchor_val,
            "refreshed": refreshed,
            **adv_metrics,
        }
```

The test `test_theta_frozen_during_refresh_adversary_step` patches `trainable_parameters_all` onto the model because `TabICLModel.trainable_parameters()` filters on `requires_grad` and would return nothing while frozen. The scheme itself uses the `_theta_params` list captured at construction.

- [ ] **Step 5: Run the tests and confirm they pass.**

Run: `conda run -n tabzz python -m pytest tests/test_unified_scheme.py -q`
Expected: PASS.

- [ ] **Step 6: Commit.**

```bash
git add src/tabzz/config/base.py src/tabzz/training/scheme/unified.py tests/test_unified_scheme.py
git commit -m "feat(scheme): unified TrainingScheme — fresh batches, frozen scorer, per-batch beta (F0,F1,F9,F13)"
```

### Task 7: Pathwise contract — APT-style insurance test (F0, F10)

**Files:**
- Test: `tests/test_pathwise_contract.py`. No production code is expected; if a test fails, fix `unified.py` or `adversaries.py`.

**Interfaces:**
- Consumes: `TrainingScheme`, `Adversary`, `RawLossReward`, `RegretReward` and `SchemeConfig.adversary_reset_every`.

- [ ] **Step 1: Write the tests.** Create `tests/test_pathwise_contract.py`:

```python
import pytest
import torch
import torch.nn as nn

from tabzz.config.base import SchemeConfig
from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.interfaces.prior import Prior
from tabzz.losses.registry import make_loss
from tabzz.priors.baselines import OracleBaseline
from tabzz.priors.rewards import RawLossReward, RegretReward
from tabzz.training.scheme.adversaries import Adversary
from tabzz.training.scheme.unified import TrainingScheme
from tests.helpers import tiny_regression_model


class ToyLinearSCMPrior(nn.Module, Prior):
    """y = X·w + noise with learnable w — a trainable generator (APT-style)."""

    def __init__(self, H=4, T=32, batch_size=2):
        nn.Module.__init__(self)
        self.w = nn.Parameter(torch.full((H,), 0.5))
        self.w0 = self.w.detach().clone()
        self.H, self.T, self.batch_size = H, T, batch_size

    def sample(self, batch_size, *, generator):
        X = torch.randn(batch_size, self.T, self.H, generator=generator)
        y = X @ self.w + 0.1 * torch.randn(batch_size, self.T, generator=generator)
        B, T = batch_size, self.T
        return SyntheticBatch(X=X, y=y, d=torch.full((B,), self.H), seq_lens=torch.full((B,), T),
                              train_sizes=torch.full((B,), T // 2), task="regression")


class ToyPathwiseAdversary(Adversary):
    mode = "pathwise"
    within_batch_tilt = False

    def __init__(self, prior):
        super().__init__(prior)
        self.opt = torch.optim.SGD(prior.parameters(), lr=0.1)
        self.record = {}

    def step(self, ctx):
        self.record["w_grad_before"] = None if self.prior.w.grad is None else self.prior.w.grad.clone()
        self.record["theta_frozen"] = all(not p.requires_grad for p in ctx_theta(ctx))
        self.opt.zero_grad()
        obj = ctx.reward.objective(ctx.model, ctx.weighted[0].batch).mean()
        (-obj).backward()
        self.record["w_grad"] = self.prior.w.grad.detach().clone()
        self.opt.step()
        return {"adv_obj": float(obj)}

    def reset(self):
        with torch.no_grad():
            self.prior.w.copy_(self.prior.w0)


_THETA = {}


def ctx_theta(ctx):
    return _THETA["params"]


def _scheme(reward_kind="raw", reset_every=0):
    torch.manual_seed(0)
    model = tiny_regression_model()
    loss_fn = make_loss("crps", num_quantiles=999)
    reward = RawLossReward(loss_fn) if reward_kind == "raw" else RegretReward(loss_fn, OracleBaseline(loss_fn))
    adv = ToyPathwiseAdversary(ToyLinearSCMPrior())
    opt = torch.optim.SGD(model.trainable_parameters(), lr=1e-3)
    cfg = SchemeConfig(init="scratch", cross_fit=False, adversary_reset_every=reset_every)
    s = TrainingScheme(model, adv, reward, loss_fn, opt, cfg)
    _THETA["params"] = s._theta_params
    return s, adv


def test_generator_gets_ascent_gradient():
    s, adv = _scheme()
    s.step(torch.Generator().manual_seed(0))
    g = adv.record["w_grad"]
    assert torch.isfinite(g).all() and g.abs().sum() > 0


def test_no_gradient_crosses_between_players():
    s, adv = _scheme()
    s.step(torch.Generator().manual_seed(0))
    assert adv.record["w_grad_before"] is None  # θ step used a detached batch
    assert adv.record["theta_frozen"] is True  # adversary ran with θ frozen
    assert all(p.requires_grad for p in s._theta_params)  # restored afterwards


def test_reset_restores_initial_weights():
    s, adv = _scheme(reset_every=1)
    s.step(torch.Generator().manual_seed(0))
    assert torch.equal(adv.prior.w.detach(), adv.prior.w0)


def test_pathwise_with_gbdt_style_regret_rejected():
    with pytest.raises(ValueError, match="not differentiable"):
        _scheme(reward_kind="regret")
```

- [ ] **Step 2: Run the tests.**

Run: `conda run -n tabzz python -m pytest tests/test_pathwise_contract.py -q`
Expected: PASS. If `test_no_gradient_crosses_between_players` fails because `w.grad` is populated before the adversary step, the θ step is not using `detach_batch(wb.loss_batch)`. Fix that in `unified.py`, not in the test.

- [ ] **Step 3: Commit.**

```bash
git add tests/test_pathwise_contract.py
git commit -m "test(scheme): pathwise contract — APT-style trainable-SCM adversary fits the loop (F0,F10)"
```

### Task 8: Builder, presets, runner migration and seeding order (F0, F11, F14 part 1)

**Files:**
- Create: `src/tabzz/training/scheme/build.py`
- Modify:
  - `src/tabzz/training/scheme/__init__.py`
  - `experiments/paper1/configs.py`
  - `experiments/paper1/run_experiment.py`
- Test:
  - `tests/test_build_scheme.py`
  - update the existing config tests (see Step 6)

**Interfaces:**
- Consumes: everything in Part A.
- Produces:
  - `build_scheme(cfg: SchemeConfig, *, model, prior, loss_fn, baseline, lr: float, grad_clip: float = 1.0, learnable_hp_cfg: LearnableHPConfig | None = None) -> TrainingScheme`.
  - `ExperimentConfig.scheme_cfg: SchemeConfig`. This replaces `tilt_cfg` and `round_cfg`.
  - `ModelConfig.trainable` is used here; the field itself is added in Task 10. Until then, pass the `trainable=` kwarg through `setattr`.

- [ ] **Step 1: Write the failing tests.** Create `tests/test_build_scheme.py`:

```python
import pytest
import torch

from experiments.paper1.configs import CONFIGS
from tabzz.config.base import LearnableHPConfig, SchemeConfig
from tabzz.losses.registry import make_loss
from tabzz.priors.baselines import OracleBaseline
from tabzz.training.scheme import build_scheme
from tabzz.training.scheme.adversaries import NoAdversary, ReinforceHPAdversary, ReweightAdversary
from tests.helpers import RegressionMockPrior, tiny_regression_model


def _build(adversary, prior=None, **kw):
    loss_fn = make_loss("crps", num_quantiles=999)
    return build_scheme(
        SchemeConfig(init="scratch", adversary=adversary, **kw),
        model=tiny_regression_model(), prior=prior or RegressionMockPrior(batch_size=4),
        loss_fn=loss_fn, baseline=OracleBaseline(loss_fn), lr=1e-3,
        learnable_hp_cfg=LearnableHPConfig(),
    )


def test_build_adversary_types():
    assert isinstance(_build("none").adversary, NoAdversary)
    assert isinstance(_build("reweight").adversary, ReweightAdversary)


def test_build_reshape_hp_uses_adam_without_weight_decay():
    """F11: φ optimizer is Adam with weight_decay=0 (KL already anchors φ to φ0)."""
    from tabzz.config.base import PriorConfig
    from tabzz.priors.learnable_hp_prior import LearnableHPPrior

    prior = LearnableHPPrior(LearnableHPConfig(), PriorConfig(task="regression", batch_size=2, max_seq_len=32))
    s = _build("reshape_hp", prior=prior)
    assert isinstance(s.adversary, ReinforceHPAdversary)
    opt = s.adversary.phi_optimizer
    assert type(opt) is torch.optim.Adam and opt.param_groups[0]["weight_decay"] == 0.0


def test_uniform_is_uniform():
    s = _build("none")
    s.step(torch.Generator().manual_seed(0))
    assert s._last.weights.allclose(torch.full((4,), 0.25))


def test_presets_map_old_update_flags():
    assert CONFIGS["headline"].scheme_cfg.adversary == "reweight"
    assert CONFIGS["headline"].scheme_cfg.init == "released"
    assert CONFIGS["uniform_control"].scheme_cfg.adversary == "none"
    assert CONFIGS["reshaping_on"].scheme_cfg.adversary == "reshape_hp"
    assert CONFIGS["reshaping_on"].scheme_cfg.init == "scratch"
    assert CONFIGS["headline_saddle"].scheme_cfg.adversary == "reweight"
    assert CONFIGS["headline_anchor"].scheme_cfg.anchor == "distill"
    assert CONFIGS["tabpfn_real_tilt"].scheme_cfg.data == "real"
    assert "learnable_crps" not in CONFIGS  # dead config removed (F0)
    for name, c in CONFIGS.items():
        assert c.scheme_cfg.beta_mode == "ess", name  # F4


def test_gate_configs_exist():
    g1, g2 = CONFIGS["g1_released_lr0"], CONFIGS["g2_uniform_full"]
    assert g1.training_cfg.lr == 0.0 and g1.scheme_cfg.adversary == "none"
    assert g2.scheme_cfg.anchor == "l2sp" and g2.model_cfg.lora_rank == 0


def test_released_init_decoupled_from_update():
    """init comes from scheme_cfg, not from update== 'round'."""
    for c in CONFIGS.values():
        if c.name.endswith("_tiny"):
            assert c.scheme_cfg.init == "scratch"
        assert c.model_cfg.pretrained == (c.scheme_cfg.init == "released")
```

- [ ] **Step 2: Run the tests and confirm they fail.**

Run: `conda run -n tabzz python -m pytest tests/test_build_scheme.py -q`
Expected: FAIL with `ImportError: cannot import name 'build_scheme'`.

- [ ] **Step 3: Implement the builder.** Create `src/tabzz/training/scheme/build.py`:

```python
"""Assemble a TrainingScheme from a SchemeConfig (spec F0)."""

import torch

from tabzz.config.base import LearnableHPConfig, SchemeConfig
from tabzz.interfaces.loss import Loss
from tabzz.interfaces.prior import Prior
from tabzz.priors.rewards import RawLossReward, RegretReward
from tabzz.training.scheme.adversaries import (
    FamilyMixtureAdversary,
    NoAdversary,
    ReinforceHPAdversary,
    ReweightAdversary,
)
from tabzz.training.scheme.anchors import DistillAnchor, L2SPAnchor
from tabzz.training.scheme.unified import TrainingScheme


def build_scheme(
    cfg: SchemeConfig,
    *,
    model,
    prior: Prior,
    loss_fn: Loss,
    baseline,
    lr: float,
    grad_clip: float = 1.0,
    learnable_hp_cfg: LearnableHPConfig | None = None,
) -> TrainingScheme:
    """Build reward, adversary, anchor and optimizer, then the scheme.

    Args:
        cfg: Scheme settings.
        model: The ICL model.
        prior: The prior the adversary controls.
        loss_fn: Training scoring rule.
        baseline: Reference floor; None selects RawLossReward.
        lr: θ learning rate.
        grad_clip: θ gradient clip norm.
        learnable_hp_cfg: Required for adversary="reshape_hp".

    Returns:
        A ready TrainingScheme.

    Raises:
        ValueError: On an adversary/prior mismatch.
    """
    reward = RawLossReward(loss_fn) if baseline is None else RegretReward(loss_fn, baseline)
    if cfg.adversary == "none":
        adversary = NoAdversary(prior)
    elif cfg.adversary == "reweight":
        adversary = ReweightAdversary(prior)
    elif cfg.adversary == "reshape_hp":
        if learnable_hp_cfg is None or not hasattr(prior, "phi"):
            raise ValueError("adversary='reshape_hp' needs a LearnableHPPrior and learnable_hp_cfg")
        phi_opt = torch.optim.Adam(prior.parameters(), lr=learnable_hp_cfg.phi_lr, weight_decay=0.0)
        adversary = ReinforceHPAdversary(prior, phi_opt, learnable_hp_cfg)
    else:
        from tabzz.priors.family_mixture import FamilyMixturePrior

        if not isinstance(prior, FamilyMixturePrior):
            raise ValueError("adversary='reshape_family' needs a FamilyMixturePrior")
        adversary = FamilyMixtureAdversary(
            prior, ema=cfg.family_ema, ess_target_frac=cfg.ess_target_frac, beta_max=cfg.beta_max
        )
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=lr, weight_decay=0.0)
    anchor = None
    if cfg.anchor == "l2sp":
        anchor = L2SPAnchor(model, cfg.gamma)
    elif cfg.anchor == "distill":
        anchor = DistillAnchor(model, cfg.gamma)
    return TrainingScheme(model, adversary, reward, loss_fn, optimizer, cfg, anchor=anchor, grad_clip=grad_clip)
```

Replace `src/tabzz/training/scheme/__init__.py` with:

```python
"""Training schemes for Direction 1.

    unified      TrainingScheme — one loop for every arm (spec F0)
    adversaries  Adversary strategies (none / reweight / reshape_hp / reshape_family)
    anchors      Anti-forgetting anchors (L2SP / quantile distillation)
    build        build_scheme(SchemeConfig, ...) -> TrainingScheme
"""

from .alternating import AlternatingScheme
from .build import build_scheme
from .round_based import RoundBasedScheme
from .unified import TrainingScheme

__all__ = ["AlternatingScheme", "RoundBasedScheme", "TrainingScheme", "build_scheme"]
```

The old scheme exports stay until Task 9.

- [ ] **Step 4: Migrate `experiments/paper1/configs.py`.**
  - In the imports, replace `RoundConfig, TiltConfig` with `SchemeConfig`.
  - In `ExperimentConfig`, replace the two fields `tilt_cfg` and `round_cfg`, and their docstring lines, with `scheme_cfg: SchemeConfig`. The docstring line is `scheme_cfg: Unified scheme settings (init/data/adversary + loop knobs).`
  - Delete `_round_cfg`, `_tiny_round_cfg` and `_tilt_cfg`.
  - Replace `_make_headline` with:

```python
def _make_headline(
    name: str,
    *,
    prior: str = "tabicl",
    reward: str = "regret",
    loss: str = "crps",
    update: str = "round",
    anchor: float = 0.0,
    seeds: list[int] | None = None,
    tiny: bool = False,
    phi_lr: float = 1e-3,
    lora_rank: int | None = None,
    trainable: str = "auto",
    lr: float | None = None,
    adversary: str | None = None,
    anchor_kind: str | None = None,
    max_steps: int | None = None,
) -> ExperimentConfig:
    """Build one experiment config. ``update`` is a preset label (spec F0).

    Preset mapping: "round" -> released init (full size), adversary reweight
    (none for *_uniform / uniform_control), 1000 steps, 8 batches per refresh;
    "saddle" -> scratch init, adversary reshape_hp for the learnable prior
    (reweight otherwise), training_cfg.max_steps, refresh every batch. Tiny
    variants always start from scratch (the released model is full-size).

    Args:
        name: Config identifier.
        prior: "tabicl", "learnable" or "real".
        reward: Baseline name for make_baseline.
        loss: Loss name for make_loss.
        update: Preset label, "round" or "saddle".
        anchor: Anchor weight γ (distillation by default when > 0).
        seeds: Seeds; defaults to [0] (tiny) or [0, 1, 2].
        tiny: Tiny model/prior/training.
        phi_lr: φ learning rate (learnable prior).
        lora_rank: Override LoRA rank.
        trainable: ModelConfig.trainable ("auto", "lora", "full", "head").
        lr: Override θ learning rate.
        adversary: Override the preset adversary.
        anchor_kind: Override the anchor kind ("l2sp" or "distill").
        max_steps: Override the step budget.

    Returns:
        ExperimentConfig.
    """
    if seeds is None:
        seeds = [0] if tiny else [0, 1, 2]
    base_name = name.removesuffix("_tiny")
    if lora_rank is None:
        if "lora_r4" in base_name:
            lora_rank = 4
        elif "lora_r64" in base_name:
            lora_rank = 64
        elif update == "round":
            lora_rank = 4 if tiny else 16
        else:
            lora_rank = 0

    init = "released" if (update == "round" and not tiny) else "scratch"
    model_cfg = _tiny_model(lora_rank) if tiny else _full_model(lora_rank, pretrained=init == "released")
    model_cfg.trainable = trainable
    prior_cfg = _tiny_prior() if tiny else _full_prior()
    training_cfg = _tiny_training(seeds[0]) if tiny else _full_training(seeds[0])

    uniform = "uniform_control" in base_name or base_name.endswith("_uniform")
    if adversary is None:
        if uniform:
            adversary = "none"
        elif update == "saddle" and prior == "learnable":
            adversary = "reshape_hp"
        else:
            adversary = "reweight"

    if update == "round":
        steps = (10 if tiny else 60) if "stage0_smoke" in base_name else (20 if tiny else 1000)
        refresh = 4 if tiny else 8
    else:
        steps = training_cfg.max_steps
        refresh = 1
    training_cfg.max_steps = max_steps if max_steps is not None else steps
    if lr is not None:
        training_cfg.lr = lr

    scheme_cfg = SchemeConfig(
        init=init,
        data="real" if prior == "real" else "synthetic",
        adversary=adversary,
        reward_refresh_every=refresh,
        anchor=anchor_kind or ("distill" if anchor > 0 else "none"),
        gamma=anchor,
    )
    learnable_hp_cfg = LearnableHPConfig(phi_lr=phi_lr) if prior == "learnable" else None
    return ExperimentConfig(
        name=name, prior=prior, reward=reward, loss=loss, update=update, anchor=anchor,
        seeds=seeds, model_cfg=model_cfg, prior_cfg=prior_cfg, training_cfg=training_cfg,
        scheme_cfg=scheme_cfg, learnable_hp_cfg=learnable_hp_cfg,
    )
```

In `_FULL_SPECS`, delete the `learnable_crps` dict. Append the two gate configs:

```python
    # -----------------------------------------------------------------
    # Phase-1 exit gates (spec §3 "Phase 1 exit criteria")
    # G1: lr=0 through the checkpoint path must reproduce released 0.2562.
    # G2: uniform real-data continued training must not hurt the released model.
    # -----------------------------------------------------------------
    dict(name="g1_released_lr0", prior="real", reward="oracle", loss="crps", update="round",
         anchor=0.0, seeds=[0], lora_rank=0, trainable="full", lr=0.0, adversary="none",
         max_steps=20),
    dict(name="g2_uniform_full", prior="real", reward="oracle", loss="crps", update="round",
         anchor=0.003, seeds=[0, 1, 2], lora_rank=0, trainable="full", lr=1e-6,
         adversary="none", anchor_kind="l2sp", max_steps=2000),
```

- [ ] **Step 5: Migrate `experiments/paper1/run_experiment.py`.**

  **5a. Replace `_run_saddle` and `_run_round`** with this single function:

```python
def _run(cfg, model, prior, loss_fn, baseline, seed: int):
    """Run the unified TrainingScheme for training_cfg.max_steps steps.

    Args:
        cfg: ExperimentConfig.
        model: TabICLModel.
        prior: Base prior.
        loss_fn: Loss function.
        baseline: Reference floor.
        seed: Seed for the data-stream generator.

    Returns:
        (optimizer, last loss).
    """
    from tabzz.training.scheme import build_scheme

    scheme = build_scheme(
        cfg.scheme_cfg,
        model=model,
        prior=prior,
        loss_fn=loss_fn,
        baseline=baseline,
        lr=cfg.training_cfg.lr,
        grad_clip=cfg.training_cfg.gradient_clipping,
        learnable_hp_cfg=cfg.learnable_hp_cfg,
    )
    g = torch.Generator()
    g.manual_seed(seed)
    metrics = {"loss": float("nan")}
    n = cfg.training_cfg.max_steps
    for step in range(n):
        metrics = scheme.step(g)
        if step % cfg.training_cfg.eval_every == 0 or step == n - 1:
            extra = "".join(f"  {k}={v:.4f}" for k, v in metrics.items() if k.startswith(("kl_phi", "pi_", "family_beta")))
            print(
                f"  step={step:5d}  loss={metrics['loss']:.4f}  excess={metrics['mean_excess']:.4f}"
                f"  beta={metrics['beta']:.3f}{'(SAT)' if metrics['beta_saturated'] else ''}"
                f"  ess={metrics['ess_frac']:.3f}  valid={metrics['valid_frac']:.2f}"
                f"  anchor={metrics['anchor']:.4g}{extra}"
            )
    return scheme.optimizer, metrics["loss"]
```

  **5b. Update `main()`:**
  - Replace the `--refresh-every` handling with `if args.refresh_every is not None: cfg.scheme_cfg.reward_refresh_every = args.refresh_every`.
  - Add these arguments:

```python
    parser.add_argument("--lr", type=float, default=None, help="Override training_cfg.lr.")
    parser.add_argument("--gamma", type=float, default=None, help="Override scheme_cfg.gamma (anchor weight).")
```
  - Add the overrides:

```python
    if args.lr is not None:
        cfg.training_cfg.lr = args.lr
    if args.gamma is not None:
        cfg.scheme_cfg.gamma = args.gamma
```
  - Update the help strings of `--max-steps` and `--eval-every` so they no longer mention saddle-only.

  **5c. Seed before building anything (F14 part 1).** Immediately after `device = args.device`, insert:

```python
    from tabzz.utils.seed import set_seed

    set_seed(seed)  # before model construction: from-scratch init and LoRA A must be seeded (F14)
```

  **5d. Replace the dispatch.** Change the `if cfg.update == "saddle": ... elif ... else ...` block to:

```python
    optimizer, last_loss = _run(cfg, model, prior, loss_fn, baseline, seed)
```

  **5e. Update the header print.** Replace the `update=...` print line with:
  `print(f"  preset={cfg.update}, init={cfg.scheme_cfg.init}, adversary={cfg.scheme_cfg.adversary}, anchor={cfg.scheme_cfg.anchor}:{cfg.scheme_cfg.gamma}, seed={seed}, device={device}")`
  Also delete the `reference_refresh_every` print.

- [ ] **Step 6: Update the existing config tests.** Find the old field references:

Run: `grep -rn "round_cfg\|tilt_cfg\|RoundConfig\|TiltConfig\|learnable_crps" tests/ experiments/ --include=*.py`

Rewrite each assertion that uses `round_cfg` or `tilt_cfg` in `tests/test_experiment_configs.py`, `tests/test_paper1_reshaping_configs.py`, `tests/test_paper1_tabpfn_configs.py` and `tests/test_run_experiment_checkpoint.py`, using this mapping:

| Old | New |
|---|---|
| `cfg.round_cfg.beta == 0.0` | `cfg.scheme_cfg.adversary == "none"` |
| `cfg.round_cfg.beta == 1.0` | `cfg.scheme_cfg.adversary == "reweight"` |
| `cfg.round_cfg is not None` / `cfg.update == "round"` checks of the scheme | `cfg.scheme_cfg.init == "released"` (full) or `cfg.update == "round"` (preset label unchanged) |
| `cfg.tilt_cfg is not None` | `cfg.update == "saddle"` |
| `cfg.round_cfg.gamma` | `cfg.scheme_cfg.gamma` |
| `cfg.round_cfg.rounds * cfg.round_cfg.steps_per_round` | `cfg.training_cfg.max_steps` |
| `cfg.tilt_cfg.reference_refresh_every` | `cfg.scheme_cfg.reward_refresh_every` |
| any assertion about `learnable_crps` | delete that assertion |

Keep the old scheme test files (`test_scheme.py`, `test_round_scheme.py`, `test_p5_saddle_polish.py`) untouched in this task.

- [ ] **Step 7: Run the tests, then the tiny smoke runs.**

Run: `conda run -n tabzz python -m pytest tests/ -q`
Expected: PASS.

Then:

```bash
conda run -n tabzz python experiments/paper1/run_experiment.py headline_tiny --device cpu
conda run -n tabzz python experiments/paper1/run_experiment.py reshaping_on_tiny --device cpu
conda run -n tabzz python experiments/paper1/run_experiment.py uniform_control_tiny --device cpu
```
Expected: each prints `step=` lines and `Done.` For the reweight arm, `ess` is ≈ 0.5 (or `beta` is flagged `(SAT)`). For `uniform_control_tiny`, `ess` = 1.000.

- [ ] **Step 8: Commit.**

```bash
git add src/tabzz/training/scheme/build.py src/tabzz/training/scheme/__init__.py experiments/paper1/configs.py experiments/paper1/run_experiment.py tests/
git commit -m "feat(paper1): one TrainingScheme for all presets; init decoupled from update; seed before model; G1/G2 configs (F0,F11,F14)"
```

### Task 9: Delete the old schemes and port their tests (F0)

**Files:**
- Delete:
  - `src/tabzz/training/scheme/alternating.py`
  - `src/tabzz/training/scheme/round_based.py`
  - `experiments/local/l1_checks.py`, `experiments/local/l2_gate.py`, `experiments/local/l3_saddle_gate.py`
- Modify:
  - `src/tabzz/training/scheme/__init__.py`
  - `src/tabzz/config/base.py` (remove `TiltConfig`, `RoundConfig`)
  - `tests/test_shaping.py` (import path)
- Delete or port the tests in:
  - `tests/test_scheme.py`
  - `tests/test_round_scheme.py`
  - `tests/test_p5_saddle_polish.py`
  - `tests/test_config.py` (its TiltConfig/RoundConfig tests only)

- [ ] **Step 1: Port the reparam pathwise test before deleting anything.** Append to `tests/test_pathwise_contract.py`:

```python
def test_reshape_hp_reparam_pathwise_reaches_init_std_phi():
    """The real pathwise path: LearnableHPPrior(reparam) + RawLossReward through the loop."""
    from tabzz.config.base import LearnableHPConfig, PriorConfig, SchemeConfig
    from tabzz.priors.learnable_hp_prior import LearnableHPPrior
    from tabzz.training.scheme import build_scheme

    torch.manual_seed(0)
    prior = LearnableHPPrior(
        LearnableHPConfig(entropy_weight=0.0, kl_scale=0.0),
        PriorConfig(task="regression", batch_size=2, max_seq_len=32, max_features=5),
        reparam=True,
    )
    s = build_scheme(
        SchemeConfig(init="scratch", adversary="reshape_hp", cross_fit=False),
        model=tiny_regression_model(), prior=prior, loss_fn=make_loss("crps", num_quantiles=999),
        baseline=None, lr=1e-3, learnable_hp_cfg=LearnableHPConfig(entropy_weight=0.0, kl_scale=0.0),
    )
    assert s.adversary.mode == "pathwise"
    before = prior.phi["init_std_log_mean"].detach().clone()
    s.step(torch.Generator().manual_seed(0))
    assert not torch.equal(prior.phi["init_std_log_mean"].detach(), before)
```

Run: `conda run -n tabzz python -m pytest tests/test_pathwise_contract.py -q`
Expected: PASS.

- [ ] **Step 2: Delete the old modules and their dedicated tests.**

```bash
git rm src/tabzz/training/scheme/alternating.py src/tabzz/training/scheme/round_based.py
git rm tests/test_round_scheme.py tests/test_p5_saddle_polish.py tests/test_scheme.py
git rm experiments/local/l1_checks.py experiments/local/l2_gate.py experiments/local/l3_saddle_gate.py
```

The deleted tests are covered as follows:
- **β-solver tests** moved to Task 1's `test_tilt.py`.
- **Scheme metrics, CRPS regression smoke and refresh amortization** are covered by `test_unified_scheme.py`.
- **Reparam pathwise** is now in `test_pathwise_contract.py`.
- **φ updates and the no-φ-optimizer case** are covered by `test_adversaries.py` and `test_build_scheme.py`.

Replace `src/tabzz/training/scheme/__init__.py` with:

```python
"""Training schemes for Direction 1.

    unified      TrainingScheme — one loop for every arm (spec F0)
    adversaries  Adversary strategies (none / reweight / reshape_hp / reshape_family)
    anchors      Anti-forgetting anchors (L2SP / quantile distillation)
    build        build_scheme(SchemeConfig, ...) -> TrainingScheme
"""

from .build import build_scheme
from .unified import TrainingScheme

__all__ = ["TrainingScheme", "build_scheme"]
```

- [ ] **Step 3: Remove `TiltConfig` and `RoundConfig`** from `src/tabzz/config/base.py`. Then fix the remaining references:

Run: `grep -rn "TiltConfig\|RoundConfig\|_guard_penalty\|AlternatingScheme\|RoundBasedScheme" src tests experiments --include=*.py`

- In `tests/test_shaping.py`, change `from tabzz.training.scheme.alternating import _guard_penalty` to `from tabzz.training.scheme.adversaries import guard_penalty as _guard_penalty`. `guard_penalty` floors β at 1e-3; the existing test passes β > 0, so its value is unchanged.
- In `tests/test_config.py`, delete the test functions that construct `TiltConfig` or `RoundConfig`.
- In `experiments/local/tabpfn_tilt_smoke.py`, replace any docstring reference to `RoundBasedScheme` with `TrainingScheme`.

After these edits the grep must return nothing.

- [ ] **Step 4: Run the full suite.**

Run: `conda run -n tabzz python -m pytest tests/ -m '' -q`
Expected: PASS. The count drops only by the deleted scheme tests.

- [ ] **Step 5: Update `CLAUDE.md`.** It is gitignored and local, so there is nothing to commit for it.
  - In the architecture table, replace the Facade row's file cell with `training/scheme/unified.py`, `training/scheme/build.py`.
  - Add a row `| Reward / Adversary seam | **Strategy** | priors/rewards.py, training/scheme/adversaries.py |`.

- [ ] **Step 6: Commit.**

```bash
git add -A src/tabzz/training/scheme src/tabzz/config/base.py tests experiments/local
git commit -m "refactor(scheme): delete AlternatingScheme/RoundBasedScheme and obsolete gates; one scheme remains (F0)"
```

---

## Part B — Model, prior and reference fixes

### Task 10: Honest trainable modes and LoRA on the released decoder (F2)

**Files:**
- Modify:
  - `src/tabzz/config/base.py` (`ModelConfig.trainable`)
  - `src/tabzz/adapters/lora.py` (`set_trainable`, released-decoder LoRA)
  - `src/tabzz/adapters/tabicl_model.py`
- Test: `tests/test_trainable_modes.py`

**Interfaces:**
- Produces:
  - `ModelConfig.trainable: str = "auto"`. "auto" means `"lora"` if `lora_rank > 0`, else `"full"`.
  - `set_trainable(module: nn.Module, mode: str) -> None`, where mode is `"lora" | "full" | "head"`. It raises `ValueError` for `"lora"` when there are no LoRA layers.

- [ ] **Step 1: Write the failing tests.** Create `tests/test_trainable_modes.py`:

```python
import pytest
import torch.nn as nn

from tabzz.adapters.lora import LoRALinear, apply_lora, set_trainable
from tests.helpers import tiny_regression_model


def _lora_numel(module):
    return sum(m.A.weight.numel() + m.B.weight.numel() for m in module.modules() if isinstance(m, LoRALinear))


def test_lora_mode_trains_only_ab():
    """F2: with LoRA, *only* A/B train — not in_proj, norms, y_encoder, decoder."""
    model = tiny_regression_model(lora_rank=4)
    n_train = sum(p.numel() for p in model.trainable_parameters())
    assert n_train == _lora_numel(model.module)


def test_full_mode_trains_everything():
    model = tiny_regression_model()
    set_trainable(model.module, "full")
    assert all(p.requires_grad for p in model.module.parameters())


def test_lora_mode_without_lora_raises():
    with pytest.raises(ValueError, match="LoRA"):
        set_trainable(tiny_regression_model().module, "lora")


class _Stub(nn.Module):
    """Mimics the released TabICL layout: plain Sequential decoder."""

    def __init__(self):
        super().__init__()
        self.col_embedder = nn.Linear(2, 2)
        self.row_interactor = nn.Linear(2, 2)
        self.icl_predictor = nn.Module()
        self.icl_predictor.tf_icl = nn.Module()
        self.icl_predictor.tf_icl.blocks = nn.ModuleList()
        self.icl_predictor.decoder = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 999))


def test_released_decoder_gets_lora():
    m = _Stub()
    apply_lora(m, rank=4, alpha=16.0, target_stages=["icl", "head"])
    assert isinstance(m.icl_predictor.decoder[0], LoRALinear)
    assert isinstance(m.icl_predictor.decoder[2], LoRALinear)
    set_trainable(m, "lora")
    assert sum(p.numel() for p in m.parameters() if p.requires_grad) == _lora_numel(m)
```

- [ ] **Step 2: Run the tests and confirm they fail.**

Run: `conda run -n tabzz python -m pytest tests/test_trainable_modes.py -q`
Expected: FAIL with `ImportError: cannot import name 'set_trainable'`.

- [ ] **Step 3: Implement.**

In `src/tabzz/config/base.py`, add this to `ModelConfig` after `lora_stages`:

```python
    trainable: str = "auto"  # "auto" | "lora" | "full" | "head" — auto = lora if lora_rank>0 else full
```

In `src/tabzz/adapters/lora.py`, replace the `if "head" in target_stages:` block of `apply_lora` with:

```python
    if "head" in target_stages:
        decoder = module.icl_predictor.decoder
        if hasattr(decoder, "trunk"):  # MonotoneQuantileHead
            decoder.trunk[0] = LoRALinear(decoder.trunk[0], rank, alpha)
            decoder.proj = LoRALinear(decoder.proj, rank, alpha)
        elif isinstance(decoder, nn.Sequential):  # released model's native decoder
            for i, layer in enumerate(decoder):
                if isinstance(layer, nn.Linear):
                    decoder[i] = LoRALinear(layer, rank, alpha)
```

Append to `src/tabzz/adapters/lora.py`:

```python
def _is_lora_param(name: str) -> bool:
    parts = name.split(".")
    return len(parts) >= 2 and parts[-2] in ("A", "B") and parts[-1] == "weight"


def set_trainable(module: nn.Module, mode: str) -> None:
    """Set requires_grad on every parameter according to ``mode`` (audit F2).

    Args:
        module: The TabICL nn.Module.
        mode: "lora" (only LoRA A/B), "full" (everything) or "head"
            (only icl_predictor.decoder).

    Raises:
        ValueError: If mode is unknown, or "lora" finds no LoRA layers.
    """
    if mode not in ("lora", "full", "head"):
        raise ValueError(f"trainable mode must be lora/full/head, got {mode!r}")
    for name, p in module.named_parameters():
        if mode == "full":
            p.requires_grad = True
        elif mode == "lora":
            p.requires_grad = _is_lora_param(name)
        else:
            p.requires_grad = name.startswith("icl_predictor.decoder.")
    if mode == "lora" and not any(p.requires_grad for p in module.parameters()):
        raise ValueError("trainable='lora' but the module has no LoRA layers (lora_rank=0?)")
```

In `src/tabzz/adapters/tabicl_model.py`, at the end of `__init__` (after the LoRA block), add:

```python
        from tabzz.adapters.lora import set_trainable

        mode = cfg.trainable if getattr(cfg, "trainable", "auto") != "auto" else (
            "lora" if cfg.lora_rank > 0 else "full"
        )
        set_trainable(self.module, mode)
```

- [ ] **Step 4: Run the tests and the LoRA/pretrained suites.**

Run: `conda run -n tabzz python -m pytest tests/test_trainable_modes.py tests/test_lora.py tests/test_pretrained_model.py tests/test_loaded_checkpoint_predictor.py -m '' -q`
Expected: PASS. Checkpoints saved before this task have no decoder LoRA keys and will not load with the current configs. They were produced under the invalidated recipe, so that is expected; note it in the task report.

- [ ] **Step 5: Commit.**

```bash
git add src/tabzz/config/base.py src/tabzz/adapters/lora.py src/tabzz/adapters/tabicl_model.py tests/test_trainable_modes.py
git commit -m "fix(lora): trainable modes; LoRA means only A/B train; wrap released decoder (F2)"
```

### Task 11: Learnable prior — log_std init, truncation, masking and rejection (F5, F7, F12)

**Files:**
- Create: `src/tabzz/priors/degenerate.py`
- Modify:
  - `src/tabzz/priors/learnable_hp_prior.py`
  - `src/tabzz/priors/hp_guards.py`
  - `src/tabzz/adapters/scm_factory.py` (`prior_type=` argument)
  - `src/tabzz/config/base.py` (`PriorConfig.min_target_std`, `PriorConfig.max_resample`)
- Test:
  - `tests/test_degenerate.py`
  - append to `tests/test_learnable_hp_prior.py`

**Interfaces:**
- Produces:
  - `is_degenerate(X: Tensor, y: Tensor, train_size: int, min_std: float, task: str) -> bool`.
  - `generate_scm_dataset(..., prior_type: str | None = None)`, which forces the SCM type when given.
  - `LearnableHPPrior.last_rejection_rate: float`.
  - `LearnableHPPrior.last_prior_types: list[str]`.

- [ ] **Step 1: Write the failing tests.**

Create `tests/test_degenerate.py`:

```python
import torch

from tabzz.priors.degenerate import is_degenerate


def test_constant_target_is_degenerate():
    assert is_degenerate(torch.rand(10, 3), torch.zeros(10), 5, 1e-3, "regression")


def test_nonfinite_is_degenerate():
    y = torch.rand(10)
    y[3] = float("nan")
    assert is_degenerate(torch.rand(10, 3), y, 5, 1e-3, "regression")


def test_normal_is_not_degenerate():
    assert not is_degenerate(torch.rand(10, 3), torch.randn(10), 5, 1e-3, "regression")
```

Append to `tests/test_learnable_hp_prior.py`:

```python
def _prior(**kw):
    from tabzz.config.base import LearnableHPConfig, PriorConfig
    from tabzz.priors.learnable_hp_prior import LearnableHPPrior

    return LearnableHPPrior(LearnableHPConfig(), PriorConfig(task="regression", batch_size=4, max_seq_len=32, **kw))


def test_phi0_log_std_is_log_of_quarter_band():
    """F5: *_log_std stores log((hi-lo)/4); the old code stored (hi-lo)/4 and exp'd it."""
    import math

    from tabzz.adapters.scm_factory import DEFAULT_SAMPLED_HP  # re-exported (adapter seam)

    p = _prior()
    cfg = DEFAULT_SAMPLED_HP["noise_std"]
    band = (math.log(cfg["max_mean"]) - math.log(cfg["min_mean"])) / 4.0
    assert abs(float(p.phi["noise_std_log_std"].exp()) - band) < 1e-5


def test_trunc_hps_stay_in_band_at_phi0():
    from tabzz.adapters.scm_factory import DEFAULT_SAMPLED_HP  # re-exported (adapter seam)

    p = _prior()
    for _ in range(300):
        hp, _, _ = p._sample_hp_values()
        for name in ("noise_std", "init_std", "num_layers", "hidden_dim", "num_causes"):
            c = DEFAULT_SAMPLED_HP[name]
            assert float(c.get("lower_bound", 0.0)) <= hp[name] <= c["max_mean"] + 1e-6, (name, hp[name])


def test_tree_draw_masks_mlp_only_hps():
    """F12: a tree-SCM dataset contributes no log-prob gradient to MLP-only φ."""
    import torch

    p = _prior()
    _, lp, _ = p._sample_hp_values(used=p._used_hps("tree_scm"))
    lp.backward()
    assert p.phi["hidden_dim_log_mean"].grad is None or float(p.phi["hidden_dim_log_mean"].grad.abs()) == 0.0
    assert p.phi["noise_std_log_mean"].grad is not None


def test_rejection_rate_logged_and_low_at_phi0():
    import torch

    p = _prior()
    b = p.sample(4, generator=torch.Generator().manual_seed(0))
    assert torch.isfinite(b.y).all()
    assert 0.0 <= p.last_rejection_rate <= 1.0
```

The tests read `DEFAULT_SAMPLED_HP` through a re-export in `src/tabzz/adapters/scm_factory.py` (`from tabicl.prior._prior_config import DEFAULT_SAMPLED_HP  # re-export for tests`). The adapter-seam rule forbids importing `tabicl` outside `adapters/`, so the re-export is added in Step 3.

- [ ] **Step 2: Run the tests and confirm they fail.**

Run: `conda run -n tabzz python -m pytest tests/test_degenerate.py tests/test_learnable_hp_prior.py -q`
Expected: FAIL (`ModuleNotFoundError: tabzz.priors.degenerate`; `_used_hps` missing; the log_std assertion fails).

- [ ] **Step 3: Implement.**

Create `src/tabzz/priors/degenerate.py`:

```python
"""Degenerate-dataset detection (audit F7, layer 1: the prior rejects and resamples)."""

import torch
from torch import Tensor


def is_degenerate(X: Tensor, y: Tensor, train_size: int, min_std: float, task: str) -> bool:
    """True if the dataset is non-finite or (regression) has a near-constant train target.

    Args:
        X: (T, H) features.
        y: (T,) targets.
        train_size: Context rows.
        min_std: Minimum train-target std for regression.
        task: "regression" or "classification".

    Returns:
        Whether the dataset must be rejected.
    """
    if not (torch.isfinite(X).all() and torch.isfinite(y.float()).all()):
        return True
    if task == "regression" and train_size > 1:
        return float(y[:train_size].float().std()) < min_std
    return False
```

In `src/tabzz/config/base.py`, add to `PriorConfig`:

```python
    min_target_std: float = 1e-3  # F7: reject regression datasets with std(y_train) below this
    max_resample: int = 5  # F7: regeneration attempts per degenerate dataset
```

In `src/tabzz/adapters/scm_factory.py`:
- add the re-export line from Step 1;
- add the parameter `prior_type: str | None = None` to `generate_scm_dataset`, documented as `prior_type: Force "mlp_scm" or "tree_scm" (the learnable prior decides it up front so it can mask the log-prob, audit F12). None samples it.`;
- inside the retry loop, replace `prior_type = _sample_prior_type(allow_tree, reparam, mix_probas)` with `ptype = prior_type or _sample_prior_type(allow_tree, reparam, mix_probas)`, and use `ptype` in `_build_scm(ptype, ...)`;
- expose `sample_prior_type = _sample_prior_type` as a public alias.

In `src/tabzz/priors/hp_guards.py`, change the five `*_log_std` bounds from `(-4.0, 2.0)` to `(-4.0, math.log(2.0))`.

In `src/tabzz/priors/learnable_hp_prior.py`, make five changes:

(a) In `__init__`, replace `torch.tensor((hi - lo) / 4.0)` with `torch.tensor(math.log((hi - lo) / 4.0))`. Also add `self.last_rejection_rate = 0.0` and `self.last_prior_types: list[str] = []`.

(b) Add module-level constants and helpers above the class:

```python
# HPs a TreeSCM never reads, and HPs regression never reads (audit F12).
_MLP_ONLY_HPS = frozenset(
    {"mlp_activations", "block_wise_dropout", "mlp_dropout_prob", "num_layers", "hidden_dim", "init_std", "is_causal"}
)
_CLASSIFICATION_ONLY_HPS = frozenset({"multiclass_type"})


def _trunc_normal_sample(dist: torch.distributions.Normal, a: float, b: float) -> tuple[Tensor, Tensor]:
    """Inverse-CDF sample from Normal truncated to [a, b] and its truncated log-prob.

    Args:
        dist: Normal in log-space (grad flows through loc/scale into log_prob).
        a: Lower bound (may be -inf).
        b: Upper bound.

    Returns:
        (value detached, log_prob with grad to the distribution parameters).
    """
    lo = dist.cdf(torch.tensor(a))
    hi = dist.cdf(torch.tensor(b))
    mass = (hi - lo).clamp(min=1e-12)
    with torch.no_grad():
        u = lo + (hi - lo) * torch.rand(())
        u = u.clamp(1e-7, 1 - 1e-7)
        x = dist.icdf(u).clamp(max=b)
        if a > float("-inf"):
            x = x.clamp(min=a)
    return x, dist.log_prob(x) - mass.log()
```

(c) Add the method:

```python
    def _used_hps(self, prior_type: str) -> frozenset[str]:
        """HP names that actually shape a dataset of this SCM type and task (F12)."""
        unused = set()
        if prior_type == "tree_scm":
            unused |= _MLP_ONLY_HPS
        if self.prior_cfg.task == "regression":
            unused |= _CLASSIFICATION_ONLY_HPS
        return frozenset(k for k in DEFAULT_SAMPLED_HP if k not in unused)
```

(d) Change the signature to `_sample_hp_values(self, used: frozenset[str] | None = None)`. Inside the loop, compute `score = used is None or hp_name in used`, and add each `dist.log_prob(...)` / `torch.log_softmax(...)[idx]` term to `log_prob` only when `score` is True. In the `meta_trunc_norm_log_scaled` non-reparam branch, replace `log_val = dist.sample()` and the following log-prob line with:

```python
                lower = float(hp_cfg.get("lower_bound", 0.0))
                a = math.log(lower) if lower > 0 else float("-inf")
                b = math.log(hp_cfg["max_mean"])
                log_val, lp = _trunc_normal_sample(dist, a, b)
                if score:
                    log_prob = log_prob + lp
```

The reparam branch is unchanged. It stays pathwise and untruncated, exactly as before.

(e) In `sample()`, make the SCM type choice explicit:
- In Phase 1 of `sample()`, draw the type per dataset *before* HPs: `ptype = sample_prior_type(allow_tree=True, reparam=self.reparam, mix_probas=(0.7, 0.3))`, then `hp_dict, lp, rt = self._sample_hp_values(used=self._used_hps(ptype))`, and keep `ptypes.append(ptype)`. Import `sample_prior_type` from `tabzz.adapters.scm_factory`.
- Pass `prior_type=pt` into `_gen` / `generate_scm_dataset`.
- After generation, **before** `torch.nan_to_num`, run the rejection loop:

```python
        rejected = 0
        results = list(results)
        for i in range(batch_size):
            attempts = 0
            while attempts < cfg.max_resample and is_degenerate(
                results[i][0], results[i][1], train_size, cfg.min_target_std, cfg.task
            ):
                rejected += 1
                attempts += 1
                ptype = sample_prior_type(allow_tree=True, reparam=self.reparam, mix_probas=(0.7, 0.3))
                hp_dict, lp, rt = self._sample_hp_values(used=self._used_hps(ptype))
                hp_dicts[i], log_probs_list[i], reparam_list[i], ptypes[i] = hp_dict, lp, rt, ptype
                results[i] = (
                    generate_reparam_dataset(hp_dict=hp_dict, reparam_tensors=rt, seq_len=seq_len,
                                             num_features=num_features_list[i], train_size=train_size,
                                             max_features=cfg.max_features, device=self.device)
                    if self.reparam else _gen(hp_dict, num_features_list[i], ptype)
                )
        self.last_rejection_rate = rejected / max(1, batch_size + rejected)
        self.last_prior_types = ptypes
```

`_gen` gains a third parameter `ptype`, and the joblib call passes it. Import `is_degenerate` from `tabzz.priors.degenerate`. In the reparam branch, `generate_reparam_dataset` must be imported at the top of `sample()` (it currently is imported inside the reparam branch only; move that import above the branch).

- [ ] **Step 4: Run the tests.**

Run: `conda run -n tabzz python -m pytest tests/test_degenerate.py tests/test_learnable_hp_prior.py tests/test_learnable_hp_nan_guard.py tests/test_hp_guards.py tests/test_shaping.py tests/test_scm_factory.py -m '' -q`
Expected: PASS. If `test_hp_guards.py` asserts the old `(-4.0, 2.0)` bound, update that assertion to `math.log(2.0)`.

- [ ] **Step 5: Commit.**

```bash
git add src/tabzz/priors src/tabzz/adapters/scm_factory.py src/tabzz/config/base.py tests/test_degenerate.py tests/test_learnable_hp_prior.py tests/test_hp_guards.py
git commit -m "fix(prior): log_std init, truncated HP draws with truncated log-prob, per-type masking, degenerate rejection (F5,F7,F12)"
```

### Task 12: TabICLPrior gets upstream HP diversity (F6, F7)

**Files:**
- Create: `src/tabzz/adapters/upstream_hp.py`
- Modify: `src/tabzz/adapters/tabicl_prior.py`
- Test: `tests/test_upstream_hp.py`

**Interfaces:**
- Produces:
  - `sample_upstream_hp_dicts(n: int, group_size: int, device: str = "cpu") -> list[dict]`.
  - `TabICLPrior.last_hps: list[dict]`.
  - `TabICLPrior.last_rejection_rate: float`.

- [ ] **Step 1: Write the failing tests.** Create `tests/test_upstream_hp.py`:

```python
import numpy as np
import torch

from tabzz.adapters.upstream_hp import sample_upstream_hp_dicts


def test_hp_diversity_and_ranges():
    """F6: the tabicl prior used hp_dict={} (one fixed SCM). Upstream sampling varies HPs."""
    hps = sample_upstream_hp_dicts(200, group_size=4)
    for name in ("noise_std", "init_std", "num_layers"):
        vals = np.array([float(h[name]) for h in hps])
        assert np.isfinite(vals).all() and vals.var() > 0, name
    assert all(h["tree_model"] in ("xgboost", "extra_trees") for h in hps)


def test_tabicl_prior_regression_uses_sampled_hps():
    from tabzz.adapters.tabicl_prior import TabICLPrior
    from tabzz.config.base import PriorConfig

    p = TabICLPrior(PriorConfig(task="regression", batch_size=4, max_seq_len=32, max_features=5))
    b = p.sample(4, generator=torch.Generator().manual_seed(0))
    assert len(p.last_hps) == 4 and len({round(float(h["noise_std"]), 8) for h in p.last_hps}) > 1
    assert torch.isfinite(b.y).all() and 0.0 <= p.last_rejection_rate <= 1.0
```

- [ ] **Step 2: Run the tests and confirm they fail.**

Run: `conda run -n tabzz python -m pytest tests/test_upstream_hp.py -q`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement.** Create `src/tabzz/adapters/upstream_hp.py`:

```python
"""Upstream TabICL hyperparameter sampling for the regression prior (audit F6).

TabICLPrior's regression path used ``hp_dict={}``, i.e. every dataset from one
fixed SCM (init_std=1, noise_std=0.01, 6 layers, hidden 20, Tanh). This mirrors
upstream ``PriorDataset.get_batch``: one meta-draw per group of
``group_size`` datasets, then per-dataset draws from the returned sub-samplers.
"""

import importlib.util
import warnings

import torch

# vendored TabICL import — only adapters/ may import from third_party
from tabicl.prior._hp_sampling import HpSamplerList
from tabicl.prior._prior_config import DEFAULT_FIXED_HP, DEFAULT_SAMPLED_HP

_HAS_XGBOOST = importlib.util.find_spec("xgboost") is not None
_warned = False


def _tree_model() -> str:
    global _warned
    if _HAS_XGBOOST:
        return "xgboost"
    if not _warned:
        warnings.warn("xgboost not installed; TreeSCM falls back to extra_trees (upstream uses xgboost)")
        _warned = True
    return "extra_trees"


def _scalar(v):
    if isinstance(v, torch.Tensor) and v.numel() == 1:
        return v.item()
    return v


def sample_upstream_hp_dicts(n: int, group_size: int, device: str = "cpu") -> list[dict]:
    """Draw ``n`` per-dataset HP dicts the way upstream PriorDataset does.

    Args:
        n: Number of datasets.
        group_size: Datasets sharing one meta-draw (upstream ``batch_size_per_gp``).
        device: Device for the samplers.

    Returns:
        List of HP dicts ready for ``generate_scm_dataset(hp_dict=...)``.
    """
    out: list[dict] = []
    tree_model = _tree_model()
    while len(out) < n:
        group = HpSamplerList(DEFAULT_SAMPLED_HP, device=device).sample()
        for _ in range(min(group_size, n - len(out))):
            hp = {k: _scalar(v() if callable(v) else v) for k, v in group.items()}
            hp["tree_model"] = tree_model
            hp["max_depth_lambda"] = DEFAULT_FIXED_HP["tree_depth_lambda"]
            hp["n_estimators_lambda"] = DEFAULT_FIXED_HP["tree_n_estimators_lambda"]
            out.append(hp)
    return out
```

Callable HP values such as activation classes are called exactly as upstream does (`v() if callable(v) else v`). If `mlp_activations` ends up an instantiated module where MLPSCM expects a class (the test would crash in MLPSCM), switch to upstream's exact two-level resolution: resolve callables once per group (`group = {k: v() if callable(v) else v}`), then once more per dataset. Check this against upstream `_dataset.py:619-646`.

In `src/tabzz/adapters/tabicl_prior.py`, rewrite `_sample_regression`'s loop:

```python
        hps = sample_upstream_hp_dicts(batch_size, cfg.batch_size_per_gp, device="cpu")
        X_list, y_list, d_list = [], [], []
        rejected = 0
        for i in range(batch_size):
            nf = int(np.random.randint(cfg.min_features, cfg.max_features + 1))
            for attempt in range(cfg.max_resample + 1):
                X, y, d = generate_scm_dataset(
                    hp_dict=hps[i], seq_len=seq_len, num_features=nf, train_size=train_size,
                    max_features=cfg.max_features, max_classes=cfg.max_classes,
                    device=self.device, task="regression", allow_tree=True,
                )
                if not is_degenerate(X, y, train_size, cfg.min_target_std, "regression"):
                    break
                if attempt < cfg.max_resample:
                    rejected += 1
                    hps[i] = sample_upstream_hp_dicts(1, 1)[0]
            X_list.append(torch.nan_to_num(X))
            y_list.append(torch.nan_to_num(y))
            d_list.append(d)
        self.last_hps = hps
        self.last_rejection_rate = rejected / max(1, batch_size + rejected)
```

Also:
- import `sample_upstream_hp_dicts` and `is_degenerate`;
- update the method docstring (remove "every dataset uses default HPs"; say "HPs sampled as upstream, audit F6");
- initialize `self.last_hps: list[dict] = []` and `self.last_rejection_rate = 0.0` in `__init__`.

- [ ] **Step 4: Run the tests.**

Run: `conda run -n tabzz python -m pytest tests/test_upstream_hp.py tests/test_regression_data.py tests/test_adapters.py -m '' -q`
Expected: PASS.

- [ ] **Step 5: Commit.**

```bash
git add src/tabzz/adapters/upstream_hp.py src/tabzz/adapters/tabicl_prior.py tests/test_upstream_hp.py
git commit -m "fix(prior): tabicl regression prior samples upstream HPs; xgboost trees when available; reject degenerate (F6,F7)"
```

### Task 13: Reference validity mask and parity (F7, F18)

**Files:**
- Modify:
  - `src/tabzz/priors/baselines/regret.py`
  - `src/tabzz/priors/baselines/tabpfn.py`
  - `experiments/tabarena/run.py`
- Test: append to `tests/test_regret_baseline.py`

**Interfaces:**
- Produces:
  - `RegretBaseline.last_valid: Tensor` (B,) bool after each call, with the default `num_ref_quantiles=199`.
  - `TabPFNRegretBaseline.last_valid`.
  - The module function `interp_extrap(tau: np.ndarray, alphas: np.ndarray, q: np.ndarray) -> np.ndarray` in `regret.py`.

- [ ] **Step 1: Write the failing tests.** Append to `tests/test_regret_baseline.py`:

```python
def test_floor_path_marks_invalid():
    """F7: a constant-target dataset is unscorable, not a near-perfect reference."""
    import torch

    from tabzz.losses.registry import make_loss
    from tabzz.priors.baselines import RegretBaseline
    from tests.helpers import RegressionMockPrior

    loss_fn = make_loss("crps", num_quantiles=999)
    rb = RegretBaseline(loss_fn, backend="histgbr", n_jobs=1)
    b = RegressionMockPrior(batch_size=2).sample(2, generator=torch.Generator().manual_seed(0))
    b.y[0] = 0.0
    rb(b)
    assert rb.last_valid.tolist() == [False, True]


def test_interp_extrap_extends_tails_linearly():
    import numpy as np

    from tabzz.priors.baselines.regret import interp_extrap

    alphas = np.array([0.1, 0.5, 0.9])
    q = np.array([-1.0, 0.0, 1.0])
    out = interp_extrap(np.array([0.05, 0.5, 0.95]), alphas, q)
    assert np.allclose(out, [-1.125, 0.0, 1.125])


def test_default_ref_quantiles_is_199():
    from tabzz.losses.registry import make_loss
    from tabzz.priors.baselines import RegretBaseline

    assert RegretBaseline(make_loss("crps", num_quantiles=999), backend="histgbr").num_ref_quantiles == 199
```

- [ ] **Step 2: Run the tests and confirm they fail.**

Run: `conda run -n tabzz python -m pytest tests/test_regret_baseline.py -q`
Expected: FAIL (`last_valid` attribute missing; `interp_extrap` missing; 49 != 199).

- [ ] **Step 3: Implement in `regret.py`.**

Add the module function:

```python
def interp_extrap(tau: np.ndarray, alphas: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Interpolate quantiles q(alphas) onto tau; extend both tails linearly (audit F18).

    Flat clamping beyond the outermost anchors understates tail spread and
    inflates the reference CRPS; linear extension from the two outermost
    anchors keeps the tails monotone (q is sorted) and assumption-light.

    Args:
        tau: Target levels (m,).
        alphas: Anchor levels (K,), ascending, K >= 2.
        q: Anchor quantiles (K,), non-decreasing.

    Returns:
        (m,) quantiles.
    """
    out = np.interp(tau, alphas, q)
    lo, hi = tau < alphas[0], tau > alphas[-1]
    s_lo = (q[1] - q[0]) / (alphas[1] - alphas[0])
    s_hi = (q[-1] - q[-2]) / (alphas[-1] - alphas[-2])
    out[lo] = q[0] + s_lo * (tau[lo] - alphas[0])
    out[hi] = q[-1] + s_hi * (tau[hi] - alphas[-1])
    return out
```

Then:
- In `_predict_quantiles` (CatBoost branch), replace `np.interp(self._tau, self._ref_alphas, qa[r])` with `interp_extrap(self._tau, self._ref_alphas, qa[r])`.
- Change the default `num_ref_quantiles: int = 49` to `199` and update its docstring.
- Replace the HistGBR σ line with out-of-fold residuals:

```python
        from sklearn.model_selection import cross_val_predict

        k = max(2, min(5, len(y_tr) // 4))
        oof = cross_val_predict(HistGradientBoostingRegressor(loss="squared_error"), X_tr, y_tr, cv=k)
        sigma = max(float((y_tr - oof).std()), 1e-6)
```

- Change `_score_one` to return `tuple[float, bool]`:
  - Every floor path (`cannot_fit`, or the `except` branch) returns `valid=False`.
  - A successful fit returns `valid=True`.
  - A non-finite `y_np` returns `(0.0, False)` immediately.
  - Apply the same to the `metric == "rmse"` path.
- Change `__call__`:

```python
        results = (Parallel(...)(...) if ... else [self._score_one(*it) for it in items])
        scores, valids = zip(*results, strict=True)
        self.last_valid = torch.tensor(valids, dtype=torch.bool)
        return torch.tensor(scores, dtype=torch.float32)
```

Keep the existing Parallel arguments. Update the docstrings to "Returns (score, valid)".

In `tabpfn.py`, make the same changes:
- use `interp_extrap` in `_predict_quantiles`;
- `_score_one` returns `(score, valid)`, with `valid=False` on the `min_train_rows` floor or a constant `y_tr`;
- `__call__` sets `last_valid`.

- [ ] **Step 4: Add the ensembling parity guard in `experiments/tabarena/run.py`.** After building the `predictor` and the `reference`, add:

```python
    pred_ens = 1 if args.loaded_checkpoint is not None or args.mode == "finetune" else args.n_estimators
    ref_ens = args.n_estimators if args.reward == "tabpfn" else 1
    if args.reward == "tabpfn" and pred_ens != ref_ens and not args.allow_ensemble_mismatch:
        raise SystemExit(
            f"Ensembling mismatch: predictor n_estimators={pred_ens}, TabPFN reference={ref_ens}. "
            "Regret would include a constant ensembling gap (audit F18). Pass --n-estimators "
            f"{pred_ens} or --allow-ensemble-mismatch."
        )
    print(f"ensembling: predictor={pred_ens} reference={ref_ens}")
```

Also add the argument `p.add_argument("--allow-ensemble-mismatch", action="store_true")`.

- [ ] **Step 5: Run the tests.**

Run: `conda run -n tabzz python -m pytest tests/test_regret_baseline.py tests/test_tabpfn_baseline.py tests/test_rmse_regret.py tests/test_baselines.py tests/test_rewards.py -m '' -q`
Expected: PASS. If a test asserts the old 49-anchor count or flat tails, update it to the new behaviour and note that in the commit body.

- [ ] **Step 6: Commit.**

```bash
git add src/tabzz/priors/baselines experiments/tabarena/run.py tests/test_regret_baseline.py
git commit -m "fix(regret): floor paths are unscorable; 199 anchors with linear tails; OOF sigma; ensembling parity guard (F7,F18)"
```

### Task 14: Deterministic data streams (F14 part 2)

**Files:**
- Modify:
  - `src/tabzz/utils/seed.py` (`seed_all`)
  - `src/tabzz/priors/learnable_hp_prior.py`
  - `src/tabzz/adapters/tabicl_prior.py`
- Test: `tests/test_determinism.py`

**Interfaces:**
- Produces: `seed_all(seed: int) -> None`, which seeds python `random`, numpy and torch globals.

- [ ] **Step 1: Write the failing tests.** Create `tests/test_determinism.py`:

```python
import torch

from tabzz.config.base import LearnableHPConfig, PriorConfig


def _batches(prior, seed, n=3):
    g = torch.Generator().manual_seed(seed)
    return [prior.sample(prior.batch_size, generator=g) for _ in range(n)]


def _same(a, b):
    return all(torch.equal(x.X, y.X) and torch.equal(x.y, y.y) for x, y in zip(a, b, strict=True))


def test_tabicl_prior_bit_identical():
    from tabzz.adapters.tabicl_prior import TabICLPrior

    cfg = PriorConfig(task="regression", batch_size=3, max_seq_len=32, max_features=5)
    assert _same(_batches(TabICLPrior(cfg), 7), _batches(TabICLPrior(cfg), 7))


def test_learnable_prior_bit_identical_serial_and_threaded():
    from tabzz.priors.learnable_hp_prior import LearnableHPPrior

    pc = PriorConfig(task="regression", batch_size=3, max_seq_len=32, max_features=5)
    a = _batches(LearnableHPPrior(LearnableHPConfig(n_jobs=1), pc), 7)
    b = _batches(LearnableHPPrior(LearnableHPConfig(n_jobs=1), pc), 7)
    c = _batches(LearnableHPPrior(LearnableHPConfig(n_jobs=2, joblib_backend="threading"), pc), 7)
    assert _same(a, b) and _same(a, c)
```

- [ ] **Step 2: Run the tests and confirm they fail.**

Run: `conda run -n tabzz python -m pytest tests/test_determinism.py -q`
Expected: FAIL. The threaded run shares global RNG state across threads, and tree fits run with `n_jobs=-1`.

- [ ] **Step 3: Implement.**

Append to `src/tabzz/utils/seed.py`:

```python
def seed_all(seed: int) -> None:
    """Seed python ``random``, numpy and torch global RNGs from one integer.

    Used per dataset inside generation workers so a dataset depends only on its
    own seed, not on thread scheduling (audit F14).

    Args:
        seed: Non-negative integer; masked to 32 bits for numpy/random.
    """
    torch.manual_seed(seed)
    np.random.seed(seed & 0xFFFFFFFF)
    random.seed(seed & 0xFFFFFFFF)
```

In `LearnableHPPrior.sample`, after the Phase-1 serial loop, draw `ds_seeds = torch.randint(0, 2**31 - 1, (batch_size,), generator=generator).tolist()`. Pass `seed=ds_seeds[i]` into `_gen`, which calls `seed_all(seed)` as its first line. The threading and loky paths must then pass the seed too, via `joblib.delayed(_gen)(h, nf, pt, s)`. Rejection-loop regenerations use `seed_all(ds_seeds[i] + 1000 * attempts)`.

In `TabICLPrior._sample_regression`, likewise draw `ds_seeds` after `seed_globals_from(generator)`. Call `seed_all(ds_seeds[i] + 1000 * attempt)` immediately before each `generate_scm_dataset` call. `sample_upstream_hp_dicts` for the batch is called after `seed_globals_from`, so it is deterministic.

If `test_tabicl_prior_bit_identical` still fails only on tree datasets, wrap generation in `generate_scm_dataset` with `joblib.parallel_config(backend="threading", n_jobs=1)` instead of the current `backend="threading"`. That makes sklearn tree fits serial, and parallel tree building is nondeterministic in sample ordering. Re-run the test.

- [ ] **Step 4: Run the tests.**

Run: `conda run -n tabzz python -m pytest tests/test_determinism.py tests/test_learnable_hp_prior.py tests/test_utils.py -m '' -q`
Expected: PASS.

- [ ] **Step 5: Commit.**

```bash
git add src/tabzz/utils/seed.py src/tabzz/priors/learnable_hp_prior.py src/tabzz/adapters/tabicl_prior.py src/tabzz/adapters/scm_factory.py tests/test_determinism.py
git commit -m "fix(seed): per-dataset seeds make prior streams bit-identical across runs and threads (F14)"
```

### Task 15: Standardize targets with train-row statistics (F15)

**Files:**
- Modify:
  - `src/tabzz/adapters/scm_factory.py`
  - `src/tabzz/priors/differentiable_scm.py`
- Test: append to `tests/test_scm_factory.py`

**Interfaces:**
- Produces: `restandardize_by_train(y: Tensor, train_size: int) -> Tensor` in `scm_factory.py`. It is differentiable, and a near-constant train set gets centering only.

- [ ] **Step 1: Write the failing tests.** Append to `tests/test_scm_factory.py`:

```python
def test_regression_targets_standardized_on_train_rows():
    """F15: train rows have mean 0 / sd 1; test rows don't enter the statistics."""
    import torch

    from tabzz.adapters.scm_factory import generate_scm_dataset

    torch.manual_seed(0)
    X, y, d = generate_scm_dataset(hp_dict={}, seq_len=64, num_features=4, train_size=40,
                                   max_features=5, max_classes=2, device="cpu", task="regression")
    ytr = y[:40]
    assert abs(float(ytr.mean())) < 1e-4 and abs(float(ytr.std(unbiased=False)) - 1.0) < 1e-3


def test_restandardize_is_differentiable_and_safe_on_constant():
    import torch

    from tabzz.adapters.scm_factory import restandardize_by_train

    y = torch.randn(20, requires_grad=True)
    restandardize_by_train(y, 10).sum().backward()
    assert y.grad is not None
    c = restandardize_by_train(torch.full((20,), 3.0), 10)
    assert torch.isfinite(c).all() and float(c.abs().max()) == 0.0
```

- [ ] **Step 2: Run the tests and confirm they fail.**

Run: `conda run -n tabzz python -m pytest tests/test_scm_factory.py -q`
Expected: FAIL with `ImportError: restandardize_by_train`.

- [ ] **Step 3: Implement.** In `scm_factory.py`, add:

```python
def restandardize_by_train(y: Tensor, train_size: int) -> Tensor:
    """Standardize targets with context-row statistics only (audit F15).

    Reg2Cls scales y over train+test rows; evaluation scales with train rows
    only, so training saw a slightly different target scale. Near-constant
    context (sd < 1e-6) is only centered, to avoid blowing up noise.

    Args:
        y: (T,) targets (may carry grad).
        train_size: Number of context rows.

    Returns:
        (T,) standardized targets.
    """
    ytr = y[:train_size]
    mu = ytr.mean()
    sd = ytr.std(unbiased=False)
    if float(sd.detach()) < 1e-6:
        return y - mu
    return (y - mu) / sd
```

In `generate_scm_dataset`, on the success path for regression, set `y_out = restandardize_by_train(y_out.float(), train_size)` before returning. In `differentiable_scm.generate_reparam_dataset`, after `X, y = _diff_standardize_pad(...)`, add `y = restandardize_by_train(y, train_size)` and import it from `tabzz.adapters.scm_factory`. Also remove "(unused; kept for call symmetry)" from `train_size`'s docstring there.

- [ ] **Step 4: Run the tests.**

Run: `conda run -n tabzz python -m pytest tests/test_scm_factory.py tests/test_learnable_hp_prior.py tests/test_regression_data.py tests/test_reparam_fd.py -m '' -q`
Expected: PASS.

- [ ] **Step 5: Commit.**

```bash
git add src/tabzz/adapters/scm_factory.py src/tabzz/priors/differentiable_scm.py tests/test_scm_factory.py
git commit -m "fix(prior): standardize synthetic targets with train-row statistics, matching eval (F15)"
```

---

## Part C — Evaluation hygiene

### Task 16: Task-level paired statistics (F16)

**Files:**
- Create: `src/tabzz/eval/stats.py`
- Modify: `experiments/local/compare_tilt_uniform.py`, `experiments/local/compare_reshaping.py`
- Test: `tests/test_eval_stats.py`

**Interfaces:**
- Produces:
  - `PairedResult` (frozen dataclass): `mean, se_task, se_split, t, mde80, ci95, n_tasks, n_splits, frac_tasks_favoring_a, seed_sd`.
  - `paired_task_level(a: pd.DataFrame, b: pd.DataFrame, *, value: str = "crps", key: tuple[str, ...] = ("task_id", "repeat", "fold"), log_ratio: bool = False, n_boot: int = 2000, seed: int = 0) -> PairedResult`.
- Scope note: the spec's optional task×seed mixed-effects model is deferred to Phase 2. Phase 1 averages seeds per split, reports the seed SD, and uses a bootstrap over tasks.

- [ ] **Step 1: Write the failing tests.** Create `tests/test_eval_stats.py`:

```python
import numpy as np
import pandas as pd

from tabzz.eval.stats import paired_task_level


def _frames(task_effect_sd=0.05, n_tasks=7, folds=3, delta=0.0, seed=0):
    rng = np.random.default_rng(seed)
    rows_a, rows_b = [], []
    for t in range(n_tasks):
        eff = rng.normal(0, task_effect_sd)
        for f in range(folds):
            base = 0.5 + rng.normal(0, 0.01)
            rows_a.append(dict(task_id=t, repeat=0, fold=f, crps=base + delta + eff))
            rows_b.append(dict(task_id=t, repeat=0, fold=f, crps=base))
    return pd.DataFrame(rows_a), pd.DataFrame(rows_b)


def test_task_level_se_exceeds_split_se_with_task_effects():
    a, b = _frames()
    r = paired_task_level(a, b)
    assert r.se_task > r.se_split
    assert r.n_tasks == 7 and r.n_splits == 21
    assert abs(r.mde80 - 2.8 * r.se_task) < 1e-12


def test_detects_large_effect():
    a, b = _frames(task_effect_sd=0.001, delta=-0.05)
    r = paired_task_level(a, b)
    assert r.t < -5 and r.ci95[1] < 0 and r.frac_tasks_favoring_a == 1.0


def test_seed_column_averaged_and_sd_reported():
    a, b = _frames()
    a2 = pd.concat([a.assign(seed=0), a.assign(seed=1, crps=a.crps + 0.01)])
    r = paired_task_level(a2, b)
    assert r.n_splits == 21 and r.seed_sd > 0
```

- [ ] **Step 2: Run the tests and confirm they fail.**

Run: `conda run -n tabzz python -m pytest tests/test_eval_stats.py -q`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement.** Create `src/tabzz/eval/stats.py`:

```python
"""Paired arm comparisons with task-level uncertainty (audit F16).

Splits of the same task are correlated, so the SE of a paired difference must
be computed over task means, not over splits (the old per-split SE overstated
significance ~1.5x). Seeds are averaged per split first; their SD is reported.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PairedResult:
    """Paired difference a − b (negative = a better for a loss).

    Attributes:
        mean: Mean of per-task mean differences.
        se_task: SE over tasks (the one to use).
        se_split: Naive SE over splits (for comparison only).
        t: mean / se_task.
        mde80: Minimum detectable effect at 80% power, 2.8·se_task.
        ci95: Bootstrap-over-tasks 95% interval.
        n_tasks: Number of tasks.
        n_splits: Number of paired splits.
        frac_tasks_favoring_a: Fraction of tasks with mean difference < 0.
        seed_sd: Mean across splits of the SD over seeds of arm a (0 if one seed).
    """

    mean: float
    se_task: float
    se_split: float
    t: float
    mde80: float
    ci95: tuple[float, float]
    n_tasks: int
    n_splits: int
    frac_tasks_favoring_a: float
    seed_sd: float


def _seed_mean(df: pd.DataFrame, key: list[str], value: str) -> tuple[pd.DataFrame, float]:
    if "seed" not in df.columns:
        return df[key + [value]], 0.0
    sd = float(df.groupby(key)[value].std(ddof=1).fillna(0.0).mean())
    return df.groupby(key, as_index=False)[value].mean(), sd


def paired_task_level(
    a: pd.DataFrame,
    b: pd.DataFrame,
    *,
    value: str = "crps",
    key: tuple[str, ...] = ("task_id", "repeat", "fold"),
    log_ratio: bool = False,
    n_boot: int = 2000,
    seed: int = 0,
) -> PairedResult:
    """Compare arm a against arm b, paired per split, uncertainty over tasks.

    Args:
        a: Records of arm a (columns: key..., value, optional "seed").
        b: Records of arm b.
        value: Metric column.
        key: Split identity columns; the first must be the task column.
        log_ratio: Use log(a/b) instead of a − b.
        n_boot: Bootstrap resamples over tasks.
        seed: Bootstrap RNG seed.

    Returns:
        PairedResult.

    Raises:
        ValueError: If fewer than 2 tasks pair up.
    """
    k = list(key)
    a1, seed_sd = _seed_mean(a, k, value)
    b1, _ = _seed_mean(b, k, value)
    m = a1.merge(b1, on=k, suffixes=("_a", "_b"))
    va, vb = m[f"{value}_a"].to_numpy(float), m[f"{value}_b"].to_numpy(float)
    m["d"] = np.log(va / vb) if log_ratio else va - vb
    per_task = m.groupby(k[0])["d"].mean().to_numpy()
    n_t, n_s = len(per_task), len(m)
    if n_t < 2:
        raise ValueError(f"need >= 2 paired tasks, got {n_t}")
    mean = float(per_task.mean())
    se_task = float(per_task.std(ddof=1) / np.sqrt(n_t))
    se_split = float(m["d"].std(ddof=1) / np.sqrt(n_s))
    rng = np.random.default_rng(seed)
    boots = rng.choice(per_task, size=(n_boot, n_t), replace=True).mean(axis=1)
    return PairedResult(
        mean=mean,
        se_task=se_task,
        se_split=se_split,
        t=mean / se_task if se_task > 0 else float("inf") * np.sign(mean),
        mde80=2.8 * se_task,
        ci95=(float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))),
        n_tasks=n_t,
        n_splits=n_s,
        frac_tasks_favoring_a=float((per_task < 0).mean()),
        seed_sd=seed_sd,
    )
```

Replace the body of `experiments/local/compare_reshaping.py`'s `main()` with:

```python
    from tabzz.eval.stats import paired_task_level

    on, off = _load("on"), _load("off")
    r = paired_task_level(on, off)
    print(f"on mean CRPS  = {on['crps'].mean():.4f}   off mean CRPS = {off['crps'].mean():.4f}")
    print(f"on - off = {r.mean:+.4f}  task-SE {r.se_task:.4f} (split-SE {r.se_split:.4f})  t={r.t:+.2f}")
    print(f"95% CI {r.ci95[0]:+.4f}..{r.ci95[1]:+.4f}  MDE80 {r.mde80:.4f}  tasks favoring on {r.frac_tasks_favoring_a:.0%}  (n_tasks={r.n_tasks})")
    print("reshaping HELPED" if r.ci95[1] < 0 else "null / no help")
```

Delete the now-unused `_paired` helper from `compare_tilt_uniform.py`. Task 17 rewrites its `main()`.

- [ ] **Step 4: Run the tests.**

Run: `conda run -n tabzz python -m pytest tests/test_eval_stats.py -q`
Expected: PASS.

- [ ] **Step 5: Commit.**

```bash
git add src/tabzz/eval/stats.py experiments/local/compare_reshaping.py experiments/local/compare_tilt_uniform.py tests/test_eval_stats.py
git commit -m "fix(eval): task-level paired SE, bootstrap CI, MDE; comparison scripts use it (F16)"
```

### Task 17: Pre-registered tilted slice (F17)

**Files:**
- Create: `src/tabzz/eval/slices.py`
- Modify: `experiments/local/compare_tilt_uniform.py`
- Test: `tests/test_slices.py`

**Interfaces:**
- Produces:
  - `freeze_tilted_slice(released: pd.DataFrame, path: str | Path, *, folds: tuple[int, ...] = (0,), threshold: float = 0.0, overwrite: bool = False) -> list[int]`
  - `load_slice(path) -> dict`, which returns `{"task_ids": list[int], "folds": list[int]}`.

- [ ] **Step 1: Write the failing tests.** Create `tests/test_slices.py`:

```python
import inspect

import pandas as pd
import pytest

from tabzz.eval.slices import freeze_tilted_slice, load_slice


def _released():
    return pd.DataFrame([
        dict(task_id=1, repeat=0, fold=0, crps=0.5, ref_score=0.4),  # reference wins -> tilted
        dict(task_id=2, repeat=0, fold=0, crps=0.3, ref_score=0.4),
        dict(task_id=1, repeat=0, fold=1, crps=0.1, ref_score=0.9),  # other fold ignored
    ])


def test_slice_from_released_dev_folds_only(tmp_path):
    ids = freeze_tilted_slice(_released(), tmp_path / "s.json", folds=(0,))
    assert ids == [1]
    assert load_slice(tmp_path / "s.json") == {"task_ids": [1], "folds": [0]}


def test_slice_cannot_depend_on_arm_outputs():
    params = list(inspect.signature(freeze_tilted_slice).parameters)
    assert params[0] == "released" and not any("arm" in p or "tilt" in p for p in params)


def test_refuses_overwrite(tmp_path):
    p = tmp_path / "s.json"
    freeze_tilted_slice(_released(), p)
    with pytest.raises(FileExistsError):
        freeze_tilted_slice(_released(), p)
```

- [ ] **Step 2: Run the tests and confirm they fail.**

Run: `conda run -n tabzz python -m pytest tests/test_slices.py -q`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement.** Create `src/tabzz/eval/slices.py`:

```python
"""Pre-registered evaluation slices (audit F17).

The "tilted region" slice must be fixed before any arm is evaluated, from the
*released* model's regret on folds that are then excluded from the arm
comparison — selecting it from an arm's own test CRPS is outcome-dependent
selection (regression to the mean).
"""

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd


def freeze_tilted_slice(
    released: pd.DataFrame,
    path: str | Path,
    *,
    folds: tuple[int, ...] = (0,),
    threshold: float = 0.0,
    overwrite: bool = False,
) -> list[int]:
    """Select tasks where the reference beats the released model and freeze them.

    Args:
        released: Released-model records with task_id, fold, crps, ref_score.
        path: JSON output path.
        folds: Folds used for selection (exclude them from arm comparisons).
        threshold: Minimum mean (crps − ref_score) to count as tilted.
        overwrite: Allow replacing an existing slice file.

    Returns:
        Sorted selected task ids.

    Raises:
        FileExistsError: If the file exists and overwrite is False.
    """
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; slices are pre-registered — pass overwrite=True deliberately")
    sel = released[released["fold"].isin(folds)]
    gap = (sel["crps"] - sel["ref_score"]).groupby(sel["task_id"]).mean()
    ids = sorted(int(t) for t in gap[gap > threshold].index)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"task_ids": ids, "folds": list(folds), "threshold": threshold,
                                "created": datetime.now(UTC).isoformat()}, indent=2))
    return ids


def load_slice(path: str | Path) -> dict:
    """Load a frozen slice.

    Args:
        path: JSON written by freeze_tilted_slice.

    Returns:
        {"task_ids": [...], "folds": [...]}.
    """
    d = json.loads(Path(path).read_text())
    return {"task_ids": d["task_ids"], "folds": d["folds"]}
```

Rewrite `experiments/local/compare_tilt_uniform.py`'s `main()` with an argparse `--slice` (required path) and `--pairs` (default: the two TabPFN pairs):

```python
def main() -> None:
    import argparse

    from tabzz.eval.slices import load_slice
    from tabzz.eval.stats import paired_task_level

    p = argparse.ArgumentParser()
    p.add_argument("--slice", required=True, help="JSON from freeze_tilted_slice (pre-registered)")
    args = p.parse_args()
    sl = load_slice(args.slice)
    for tilt_tag, unif_tag in (("tabpfn_real_tilt", "tabpfn_real_uniform"), ("tabpfn_synth_tilt", "tabpfn_synth_uniform")):
        t, u = _load(tilt_tag), _load(unif_tag)
        t, u = t[~t["fold"].isin(sl["folds"])], u[~u["fold"].isin(sl["folds"])]
        a = paired_task_level(t, u)
        print(f"[A] {tilt_tag} - {unif_tag}: {a.mean:+.4f} task-SE {a.se_task:.4f} CI {a.ci95[0]:+.4f}..{a.ci95[1]:+.4f} (tasks={a.n_tasks})")
        ts, us = t[t["task_id"].isin(sl["task_ids"])], u[u["task_id"].isin(sl["task_ids"])]
        if ts["task_id"].nunique() >= 2:
            b = paired_task_level(ts, us)
            print(f"[B] pre-registered tilted slice: {b.mean:+.4f} task-SE {b.se_task:.4f} (tasks={b.n_tasks})")
        else:
            print("[B] pre-registered tilted slice has < 2 tasks; not reported")
```

Update the module docstring: Criterion B now uses a pre-registered slice from `freeze_tilted_slice`, not the uniform arm's own test CRPS.

- [ ] **Step 4: Run the tests.**

Run: `conda run -n tabzz python -m pytest tests/test_slices.py -q`
Expected: PASS.

- [ ] **Step 5: Commit.**

```bash
git add src/tabzz/eval/slices.py experiments/local/compare_tilt_uniform.py tests/test_slices.py
git commit -m "fix(eval): pre-registered tilted slice from released-model dev folds (F17)"
```

### Task 18: Dev/eval overlap guard (F19)

**Files:**
- Create:
  - `src/tabzz/eval/tabarena/overlap.py`
  - `experiments/tabarena/check_overlap.py`
- Test: `tests/test_overlap.py`

**Interfaces:**
- Produces:
  - `fingerprint(data: TaskData) -> str`, based on the sorted target quantiles, 6 significant digits.
  - `normalize_name(name: str) -> str`.
  - `assert_disjoint(dev: list[tuple[str, TaskData]], eval_: list[tuple[str, TaskData]]) -> None`, which raises `ValueError` listing every overlap.

- [ ] **Step 1: Write the failing tests.** Create `tests/test_overlap.py`:

```python
import numpy as np
import pytest

from tabzz.eval.tabarena.loader import TaskData
from tabzz.eval.tabarena.overlap import assert_disjoint, fingerprint


def _td(i, y):
    return TaskData(task_id=i, X=np.zeros((len(y), 2)), y=np.asarray(y, float), categorical_mask=np.zeros(2, bool))


def test_same_target_same_fingerprint_despite_row_order():
    y = np.arange(100.0)
    assert fingerprint(_td(1, y)) == fingerprint(_td(2, y[::-1]))


def test_overlap_by_content_raises():
    y = np.random.default_rng(0).normal(size=200)
    with pytest.raises(ValueError, match="overlap"):
        assert_disjoint([("421", _td(1, y))], [("concrete", _td(9, y))])


def test_overlap_by_name_raises():
    with pytest.raises(ValueError, match="overlap"):
        assert_disjoint([("Concrete_Compressive", _td(1, np.arange(5.0)))], [("concrete-compressive", _td(2, np.arange(7.0)))])


def test_disjoint_passes():
    assert_disjoint([("a", _td(1, np.arange(5.0)))], [("b", _td(2, np.arange(9.0)))])
```

- [ ] **Step 2: Run the tests and confirm they fail.**

Run: `conda run -n tabzz python -m pytest tests/test_overlap.py -q`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement.** Create `src/tabzz/eval/tabarena/overlap.py`:

```python
"""Guard against dev-pool / eval-set dataset overlap (audit F19).

The dev pool (OpenML suite 335) and BeyondArena use different id spaces, so
overlap is detected by content (target-quantile fingerprint, row-order
invariant) and by normalized dataset name.
"""

import re

import numpy as np

from tabzz.eval.tabarena.loader import TaskData

_QS = (0.0, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0)


def fingerprint(data: TaskData) -> str:
    """Row-order-invariant signature of a dataset's target.

    Args:
        data: Task data.

    Returns:
        "n|q0,q1,..." with 6 significant digits.
    """
    y = np.asarray(data.y, dtype=float)
    y = y[np.isfinite(y)]
    qs = np.quantile(y, _QS) if y.size else np.array([])
    return f"{y.size}|" + ",".join(f"{v:.6g}" for v in qs)


def normalize_name(name: str) -> str:
    """Lower-case, alphanumerics only."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def assert_disjoint(dev: list[tuple[str, TaskData]], eval_: list[tuple[str, TaskData]]) -> None:
    """Raise if any eval dataset also appears in the dev pool.

    Args:
        dev: (name, data) pairs of the training/dev pool.
        eval_: (name, data) pairs of the evaluation set.

    Raises:
        ValueError: Listing every overlapping pair.
    """
    by_fp = {fingerprint(d): n for n, d in dev}
    by_name = {normalize_name(n): n for n, _ in dev}
    hits = []
    for n, d in eval_:
        fp = fingerprint(d)
        if fp in by_fp:
            hits.append(f"{n} ~ {by_fp[fp]} (content)")
        elif normalize_name(n) in by_name and not normalize_name(n).isdigit():
            hits.append(f"{n} ~ {by_name[normalize_name(n)]} (name)")
    if hits:
        raise ValueError("dev/eval overlap: " + "; ".join(hits))
```

Create `experiments/tabarena/check_overlap.py`:

```python
"""Assert the OpenML dev pool and the BeyondArena eval set share no dataset (F19).

Usage::

    python -m experiments.tabarena.check_overlap --split-types random,grouped,temporal
"""

import argparse

from tabzz.eval.tabarena import BeyondArenaSource, build_partition, default_source
from tabzz.eval.tabarena.overlap import assert_disjoint


def main() -> None:
    """Load both pools and run the guard."""
    p = argparse.ArgumentParser()
    p.add_argument("--suite", type=int, default=335)
    p.add_argument("--split-types", default="random")
    p.add_argument("--max-instances", type=int, default=10000)
    args = p.parse_args()

    dev_src = default_source(suite_id=args.suite)
    specs = dev_src.list_regression_tasks()
    dev_ids = build_partition([s.task_id for s in specs], held_out_frac=0.4, seed=0)["dev"]
    dev = [(str(t), dev_src.load_task(t)) for t in dev_ids]

    ev_src = BeyondArenaSource(max_instances=args.max_instances, task_types=tuple(args.split_types.split(",")))
    ev = [(s.name, ev_src.load_task(s.task_id)) for s in ev_src.list_regression_tasks()]
    assert_disjoint(dev, ev)
    print(f"OK: {len(dev)} dev datasets and {len(ev)} eval datasets are disjoint")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the tests.**

Run: `conda run -n tabzz python -m pytest tests/test_overlap.py -q`
Expected: PASS.

- [ ] **Step 5: Commit.**

```bash
git add src/tabzz/eval/tabarena/overlap.py experiments/tabarena/check_overlap.py tests/test_overlap.py
git commit -m "feat(eval): dev/eval overlap guard by content fingerprint and name (F19)"
```

---

## Part D — Non-code corrections and the exit gate

### Task 19: RESULTS.md, paper and docs corrections (D1, D2, D3)

**Files:**
- Modify:
  - `experiments/paper1/RESULTS.md`
  - `docs/README.md`
  - `paper/adversarial-post-training.tex` (**only** under the precondition in Step 3)

- [ ] **Step 1 (D1): Annotate RESULTS.md.** Insert at the top of `experiments/paper1/RESULTS.md`, right under the title:

```markdown
> **⚠ 2026-09-24 audit — the results below are invalidated.** None of them tested the method.
> See `docs/design/2026-09-24-d1-audit-and-reset-design.md` §2.
>
> | Result | Why it is invalid |
> |---|---|
> | Stage-1 headline vs uniform | β=1 on g≈0.03 is a no-op tilt (F4); the loss column is on memorized batches (F1) |
> | TabPFN-regret tilt, random base | Random base, plus F1, F2 and F4 |
> | TabPFN-regret tilt, released base (+0.027; 0.256→0.43) | The degradation is the recipe (F1 batch reuse ×100, F2 non-LoRA weights trainable); the tilt effect is 1.4σ at task level |
> | φ-reshaping on/off (0.469 vs 0.489) | φ₀ bug (F5), no HP diversity (F6), barely-trained models; about 1σ at task level |
>
> Re-run on branch `fix/d1-audit` after the Phase-1 gates G1 and G2 pass.
```

- [ ] **Step 2: Docs index.** Already done when the plan was written: the plan row is in `docs/README.md` and the spec is marked approved. Only verify that both are present.

- [ ] **Step 3 (D2): Paper fixes. Precondition: the user's paper edits are committed.**

Run: `git status --porcelain paper/`
Expected: empty output. **If there is any output, STOP this step.** Report "D2 blocked: the paper has uncommitted user edits" and continue with Step 4. Never commit or stash the user's paper changes.

When the precondition holds, edit `paper/adversarial-post-training.tex`:

1. Around line 108, replace `\cite{realtabpfn2025,mitra2025}` with `\cite{realtabpfn2025}`. Mitra mixes *synthetic* priors, so cite it where the paper discusses prior design, with the sentence `Mixtures of synthetic priors (Mitra \cite{mitra2025}) and richer prior families \cite{oprior2026} improve TFMs by design rather than by adaptation.`
2. Add these `\bibitem` entries next to the existing ones. The authors and venues were verified 2026-09-24; see `docs/research/2026-09-24-literature-comparison.md`.

```latex
\bibitem{paired2020} M.~Dennis, N.~Jaques, E.~Vinitsky, A.~Bayen, S.~Russell, A.~Critch, S.~Levine. Emergent complexity and zero-shot transfer via unsupervised environment design. \emph{NeurIPS}, 2020. arXiv:2012.02096.
\bibitem{graves2017} A.~Graves, M.~G.~Bellemare, J.~Menick, R.~Munos, K.~Kavukcuoglu. Automated curriculum learning for neural networks. \emph{ICML}, 2017. arXiv:1704.03003.
\bibitem{oprior2026} M.~Bouadi, N.~Bouarour, V.~Kulkarni, S.~Dubey, A.~Tanna, V.~K.~Sankarapu. Shaping the prior: how synthetic task distributions determine tabular foundation model quality. arXiv:2605.18971, 2026.
\bibitem{coverage2026} H.~Zhao, R.~Thompson, D.~M.~Steinberg, A.~Rahman, E.~V.~Bonilla, C.~S.~Ong. From synthetic priors to model behavior: structural coverage in tabular foundation models. arXiv:2609.06912, 2026.
\bibitem{tabdpt2025} TabDPT: scaling tabular foundation models on real data. \emph{NeurIPS}, 2025. arXiv:2410.18164.
\bibitem{arnold2021} S.~M.~R.~Arnold, G.~S.~Dhillon, A.~Ravichandran, S.~Soatto. Uniform sampling over episode difficulty. \emph{NeurIPS}, 2021.
\bibitem{drmaml2023} Q.~Wang, Y.~Lv, Y.~Feng, Z.~Xie, J.~Huang. A simple yet effective strategy to robustify the meta learning paradigm. arXiv:2310.00708, 2023.
\bibitem{trmaml2020} L.~Collins, A.~Mokhtari, S.~Shakkottai. Task-robust model-agnostic meta-learning. \emph{NeurIPS}, 2020.
\bibitem{wang2025adv} C.~Wang, Y.~Lv, Y.~Mao, Y.~Qu, Y.~Xu, X.~Ji. Robust fast adaptation from adversarially explicit task distribution generation. \emph{KDD}, 2025.
\bibitem{byrd2019} J.~Byrd, Z.~C.~Lipton. What is the effect of importance weighting in deep learning? \emph{ICML}, 2019.
\bibitem{decoupledpfn2026} Decoupled PFNs. arXiv:2605.06413, 2026.
```

   For `tabdpt2025` and `decoupledpfn2026`, fetch the author lists from the arXiv abstract pages before committing. A title-only entry is the defect the referee flagged.

3. Cite PAIRED and Graves where the regret reward is introduced: `Regret as the adversary's reward follows PAIRED \cite{paired2020}, which uses it to avoid unsolvable environments; adaptive sampling over task families follows \cite{graves2017}.`
4. Run `grep -n "exact\|guarantee" paper/adversarial-post-training.tex`. In the abstract and contributions:
   - replace "exact" (anti-collapse) with "approximate, in expectation";
   - replace "monotone ... guarantee" with "conditional per-round improvement".
5. Wherever the paper claims regret avoids degenerate data, add: `(This is shown empirically in Section~\ref{sec:experiments}; our first implementation rewarded degenerate data through a reference floor, fixed in the released code.)`

Build the paper with `pdflatex` twice, from `paper/`, to confirm it compiles.

- [ ] **Step 4 (D3): Memory.** This was done during the audit session (2026-09-24). Only verify: `grep -l "SUPERSEDED 2026-09-24" ~/.claude/projects/C--D-Side-Projects-TabZZ/memory/*.md` should list 3 files. There is nothing to commit.

- [ ] **Step 5: Commit.**

```bash
git add experiments/paper1/RESULTS.md
git commit -m "docs: mark pre-audit results invalid (D1)"
```

Only if Step 3 ran:

```bash
git add paper/adversarial-post-training.tex paper/adversarial-post-training.pdf
git commit -m "docs(paper): fix Mitra citation, add missing related work, soften exact/guarantee claims (D2)"
```

### Task 20: Phase-1 exit — local smoke, then the GPU gates

**Files:**
- Create: `experiments/local/phase1_smoke.py`

- [ ] **Step 1: Write the smoke script.** Create `experiments/local/phase1_smoke.py`:

```python
"""Phase-1 exit smoke (spec §3 exit criterion 2), CPU, tiny configs.

Checks: the reweight arm reaches ESS ≈ 0.5 (or reports saturation), g has
non-zero spread, and the learnable prior's degenerate rejection rate at φ0 is
below 5%.
"""

import torch

from tabzz.adapters.tabicl_model import TabICLModel
from tabzz.config.base import LearnableHPConfig, PriorConfig, SchemeConfig
from tabzz.losses.registry import make_loss
from tabzz.priors.baselines import make_baseline
from tabzz.priors.learnable_hp_prior import LearnableHPPrior
from tabzz.training.scheme import build_scheme
from tabzz.utils.seed import set_seed


def main() -> None:
    """Run 12 steps of the reweight arm on the learnable prior and report."""
    set_seed(0)
    from experiments.paper1.configs import _tiny_model

    model = TabICLModel(_tiny_model(0), device="cpu")
    loss_fn = make_loss("crps", num_quantiles=999)
    prior = LearnableHPPrior(LearnableHPConfig(), PriorConfig(task="regression", batch_size=8, max_seq_len=64, max_features=8))
    s = build_scheme(
        SchemeConfig(init="scratch", adversary="reweight", reward_refresh_every=4),
        model=model, prior=prior, loss_fn=loss_fn, baseline=make_baseline("regret", loss_fn),
        lr=1e-3, learnable_hp_cfg=LearnableHPConfig(),
    )
    g = torch.Generator().manual_seed(0)
    ess, spread, rej = [], [], []
    for _ in range(12):
        m = s.step(g)
        ess.append((m["ess_frac"], m["beta_saturated"]))
        spread.append(float(s._last.excess.max() - s._last.excess.min()))
        rej.append(prior.last_rejection_rate)
    ok_ess = all(abs(e - 0.5) < 0.1 or sat for e, sat in ess)
    ok_spread = max(spread) > 0
    ok_rej = sum(rej) / len(rej) < 0.05
    print(f"ESS≈0.5 or saturated: {ok_ess}  {ess}")
    print(f"g spread > 0:        {ok_spread}  max={max(spread):.4f}")
    print(f"rejection < 5%:      {ok_rej}  mean={sum(rej) / len(rej):.3f}")
    if not (ok_ess and ok_spread and ok_rej):
        raise SystemExit("PHASE-1 SMOKE FAILED")
    print("PHASE-1 SMOKE PASSED")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the full suite and the smoke.**

```bash
conda run -n tabzz python -m pytest tests/ -m '' -q
conda run -n tabzz python -m experiments.local.phase1_smoke
conda run -n tabzz ruff check src tests experiments
```
Expected:
- all tests pass;
- `PHASE-1 SMOKE PASSED`;
- ruff is clean. Fix any ruff findings in the files this plan touched.

- [ ] **Step 3: Commit.**

```bash
git add experiments/local/phase1_smoke.py
git commit -m "test(local): Phase-1 exit smoke (ESS, reward spread, rejection rate)"
```

- [ ] **Step 4: Hand the GPU gates to the user. Do not run them.** They need a T4 (Kaggle) or a rented 24 GB GPU. Report these exact commands. They follow the existing Kaggle workflow in `kaggle/` (git-excluded).

**Overlap guard:**

```bash
python -m experiments.tabarena.check_overlap --split-types random,grouped,temporal
```
Expected: `OK: ... disjoint`.

**G1 (lr=0 reproduces the released model):**

```bash
python experiments/paper1/run_experiment.py g1_released_lr0 --device cuda --out ckpt/g1.pt
python -m experiments.tabarena.run --benchmark beyondarena --pool held_out --allow-held-out \
  --mode in_context --loaded-checkpoint ckpt/g1.pt --loaded-config g1_released_lr0 \
  --splits-per-task 3 --n-estimators 1 --device cuda --out runs/tabarena/g1.csv
```
Pass: mean CRPS 0.2562 ± 0.001 on the same 7-task set as before, which confirms the eval path is sound after F2's decoder LoRA and the F15 change.

**G2 (uniform post-training does not hurt):** sweep `--lr {3e-7,1e-6,3e-6}` × `--gamma {0,0.003}`, seed 0 first:

```bash
python experiments/paper1/run_experiment.py g2_uniform_full --device cuda --lr 1e-6 --gamma 0.003 --out ckpt/g2_lr1e-6_g0.003.pt
python -m experiments.tabarena.run ... --loaded-checkpoint ckpt/g2_lr1e-6_g0.003.pt --loaded-config g2_uniform_full --out runs/tabarena/g2_lr1e-6_g0.003.csv
```
Pass: for at least one setting, held-out CRPS ≤ released + 1 task-level SE, computed by `paired_task_level(g2, released)`. **If no setting passes, stop and re-plan** (spec §3). Record the steps/s of the G2 run to size the Phase-3 matrix (spec §8 Q3).

- [ ] **Step 5: Offer branch cleanup; do not do it unasked.** Ask the user whether to delete the stale local branches `feat/post-training`, `feat/pretrain-shaping` and `rmse-regret` (0 commits ahead of master), and whether to push `fix/d1-audit`.
