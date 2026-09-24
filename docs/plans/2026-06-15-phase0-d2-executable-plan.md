# Phase 0 — Shared D2 (ScoringRule + Monotone Head + CRPS) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development
> (recommended) or superpowers:executing-plans to implement this plan task-by-task.
> Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Land the shared D2 foundation on `master` — a `ScoringRule` seam, a
structurally non-crossing median-anchored quantile head, a differentiable
trapezoid-pinball CRPS loss, a continuous-target regression data path, and a loss
registry — so both pre-training (Phase 1) and post-training (Phase 2) can run
against CRPS + the monotone head by config alone.

**Architecture:** Keep the existing loss seam `Loss.__call__(prediction, batch) -> (B,)`;
no `ModelOutput` type. `ScoringRule` is a `runtime_checkable` `Protocol` = that
signature plus `is_strictly_proper: bool`. The monotone head replaces TabICL's
`ICLearning.decoder` (the independent-quantile projection) via the one sanctioned
adapter override. CRPS is reimplemented as `2·∫pinball dτ` (trapezoid) — measured
~3.6× faster than, and numerically identical to, the vendored `QuantileDistribution.crps`
(see `2026-06-15-plan-code-v2.md` §0.4).

**Tech Stack:** Python 3.13, PyTorch 2.10, pytest, conda env `tabzz`. Modern typing
(`X | Y`, `list[X]`), Google docstrings, no `from __future__`.

**Binding decisions:** see `2026-06-15-plan-code-v2.md` §0.3 (contracts) and §0.4
(CRPS reimplement). **Hard rules (CLAUDE.md):** never touch `third_party/`; `tabicl`
imported only in `adapters/`; every `Loss.__call__` returns **unreduced `(B,)`**;
TDD (test file first); `train_sizes.min()` split; `col_feature_group=False`;
local = `ModelConfig.tiny()`.

**Run the suite:** `conda run -n tabzz python -m pytest tests/ -v`

---

## File Structure

| File | Responsibility | Create/Modify |
|---|---|---|
| `src/tabzz/interfaces/scoring.py` | `ScoringRule` Protocol | Create |
| `src/tabzz/losses/nll.py` | Declare `is_strictly_proper` | Modify |
| `src/tabzz/losses/monotone_head.py` | `MonotoneQuantileHead` nn.Module | Create |
| `src/tabzz/adapters/tabicl_head.py` | Swap `ICLearning.decoder` | Create |
| `src/tabzz/adapters/tabicl_model.py` | `task`/`max_classes=0` wiring | Modify |
| `src/tabzz/config/base.py` | `ModelConfig.task` field | Modify |
| `src/tabzz/losses/crps.py` | CRPS (trapezoid pinball) + scorer | Create |
| `src/tabzz/losses/registry.py` | `make_loss(name)` factory | Create |
| `src/tabzz/adapters/scm_factory.py` | regression (`num_classes=0`) path | Modify |
| `src/tabzz/interfaces/dataset.py` | `SyntheticBatch.task` field | Modify |
| `tests/test_scoring.py` … `tests/test_registry.py` | one test file per module | Create |

**Task order:** S1 and S0 are independent; S2 depends on S0's continuous batch for
its integration test; S3 depends on S2's output shape; S4 depends on S1+S3.
Recommended sequence: **S1 → S0 → S2 → S3 → S4**.

---

## Task S1: `ScoringRule` Protocol + NLL conformance

**Files:**
- Create: `src/tabzz/interfaces/scoring.py`
- Modify: `src/tabzz/losses/nll.py`
- Test: `tests/test_scoring.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_scoring.py
import torch
from tabzz.interfaces.scoring import ScoringRule
from tabzz.losses.nll import NLLLoss
from tabzz.interfaces.dataset import SyntheticBatch


def _make_batch(B=4, T=16, H=8, C=3, train_n=12):
    return SyntheticBatch(
        X=torch.randn(B, T, H),
        y=torch.randint(0, C, (B, T)),
        d=torch.full((B,), H, dtype=torch.long),
        seq_lens=torch.full((B,), T, dtype=torch.long),
        train_sizes=torch.full((B,), train_n, dtype=torch.long),
    )


def test_nll_satisfies_scoring_rule_protocol():
    loss = NLLLoss()
    assert isinstance(loss, ScoringRule)
    assert loss.is_strictly_proper is True


def test_nll_output_unchanged_after_retrofit():
    torch.manual_seed(0)
    loss = NLLLoss()
    batch = _make_batch()
    logits = torch.randn(4, 4, 3)
    out = loss(logits, batch)
    assert out.shape == (4,)
    # log score is finite and non-negative
    assert torch.isfinite(out).all() and (out >= 0).all()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `conda run -n tabzz python -m pytest tests/test_scoring.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'tabzz.interfaces.scoring'`.

- [ ] **Step 3: Create the Protocol**

```python
# src/tabzz/interfaces/scoring.py
from typing import Protocol, runtime_checkable

import torch

from .dataset import SyntheticBatch


@runtime_checkable
class ScoringRule(Protocol):
    """A proper scoring rule usable as both training loss and tilt reward.

    The D1×D2 unification seam (paper §7): the training loss and the tilt reward
    must be the *same* proper rule for regret to mean distance-from-optimal.
    Structurally identical to the `Loss` call signature, plus a propriety flag.

    Attributes:
        is_strictly_proper: True iff the rule is a strictly proper scoring rule.
            The D1×D2 composition guard requires this for CRPS-style rewards.
    """

    is_strictly_proper: bool

    def __call__(
        self, prediction: torch.Tensor, batch: SyntheticBatch
    ) -> torch.Tensor:
        """Score per-dataset, unreduced.

        Args:
            prediction: Model output (class logits or quantiles), leading dim B.
            batch: The SyntheticBatch whose test targets are scored.

        Returns:
            Per-dataset scores of shape (B,). No reduction.
        """
        ...
```

- [ ] **Step 4: Declare conformance on NLLLoss**

In `src/tabzz/losses/nll.py`, add the class attribute immediately under the
class docstring (the local log score is strictly proper):

```python
class NLLLoss(Loss):
    """Per-dataset mean cross-entropy over test rows (unreduced).
    ...
    """

    is_strictly_proper = True
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `conda run -n tabzz python -m pytest tests/test_scoring.py tests/test_nll_loss.py -v`
Expected: PASS (all).

- [ ] **Step 6: Commit**

```bash
git add src/tabzz/interfaces/scoring.py src/tabzz/losses/nll.py tests/test_scoring.py
git commit -m "feat(d2): add ScoringRule protocol; NLL declares strict propriety"
```

---

## Task S0: Regression data path (continuous targets)

**Files:**
- Modify: `src/tabzz/interfaces/dataset.py`
- Modify: `src/tabzz/adapters/scm_factory.py`
- Test: `tests/test_regression_data.py`

**Key fact:** `Reg2Cls.__init__` maps `num_classes == 0 → class_assigner = None`
(`_reg2cls.py:286`), and `forward` standard-scales `y` *before* the skipped class
step (`:322-328`). So passing `num_classes=0` yields continuous, standardized `y`
with all the X feature processing intact. No new SCM code is needed.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_regression_data.py
import torch
from tabzz.adapters.scm_factory import generate_scm_dataset
from tabzz.interfaces.dataset import SyntheticBatch


def test_regression_yields_continuous_y():
    X, y, d = generate_scm_dataset(
        hp_dict={},
        seq_len=64,
        num_features=5,
        train_size=48,
        max_features=20,
        max_classes=10,
        device="cpu",
        task="regression",
    )
    assert X.shape == (64, 20)
    assert y.shape == (64,)
    assert y.dtype == torch.float32
    assert torch.isfinite(y).all()
    # continuous target: more distinct values than any class count
    assert torch.unique(y).numel() > 10


def test_batch_task_field_roundtrips():
    b = SyntheticBatch(
        X=torch.randn(2, 8, 4),
        y=torch.randn(2, 8),
        d=torch.full((2,), 4, dtype=torch.long),
        seq_lens=torch.full((2,), 8, dtype=torch.long),
        train_sizes=torch.full((2,), 6, dtype=torch.long),
        task="regression",
    )
    assert b.task == "regression"
    # split still works on float y
    _, y_tr, _, y_te = b.split(0)
    assert y_tr.dtype == torch.float32 and y_te.shape == (2,)


def test_classification_path_default_unchanged():
    X, y, d = generate_scm_dataset(
        hp_dict={}, seq_len=64, num_features=5, train_size=48,
        max_features=20, max_classes=10, device="cpu",
    )
    assert y.dtype == torch.int64  # default task still discretizes
```

- [ ] **Step 2: Run test to verify it fails**

Run: `conda run -n tabzz python -m pytest tests/test_regression_data.py -v`
Expected: FAIL — `generate_scm_dataset() got an unexpected keyword argument 'task'`
and `SyntheticBatch.__init__() got an unexpected keyword argument 'task'`.

- [ ] **Step 3: Add `task` to SyntheticBatch**

In `src/tabzz/interfaces/dataset.py`, add a field with a default (keeps all
existing constructors working):

```python
@dataclass
class SyntheticBatch:
    """One batch of synthetic datasets from the prior.
    ...
    """

    X: Tensor            # (B, T, H)
    y: Tensor            # (B, T)
    d: Tensor            # (B,)
    seq_lens: Tensor     # (B,)
    train_sizes: Tensor  # (B,)
    task: str = "classification"  # "classification" | "regression"
```

- [ ] **Step 4: Add the regression branch to the SCM factory**

In `src/tabzz/adapters/scm_factory.py`, thread a `task` argument and switch the
class count + return dtype. Change the signature and the two affected lines:

```python
def generate_scm_dataset(
    hp_dict: dict,
    seq_len: int,
    num_features: int,
    train_size: int,
    max_features: int,
    max_classes: int,
    device: str,
    task: str = "classification",
) -> tuple[Tensor, Tensor, Tensor]:
    """Generate one (X, y, d) dataset triple via MLPSCM + Reg2Cls.

    Args:
        ...
        task: "classification" discretizes y into 2..max_classes classes;
            "regression" sets num_classes=0 so Reg2Cls keeps continuous,
            standard-scaled targets (its class_assigner becomes None).

    Returns:
        X: (seq_len, max_features) float tensor, zero-padded to max_features.
        y: (seq_len,) long class labels (classification) or float targets
            (regression).
        d: scalar long tensor — number of active (non-constant) features.
    """
    num_classes = 0 if task == "regression" else np.random.randint(2, max_classes + 1)
```

Then at the return inside the retry loop, cast `y` per task (replace the
existing `y_b.squeeze(0).long()`):

```python
        if (d_b > 0).all() and Prior.sanity_check(X_b, y_b, train_size):
            y_out = y_b.squeeze(0)
            y_out = y_out.float() if task == "regression" else y_out.long()
            return X_b.squeeze(0).float(), y_out, d_b.squeeze(0)
```

And the fallback `y_fallback` for regression must be float:

```python
    y_fallback = torch.zeros(
        seq_len, dtype=torch.float32 if task == "regression" else torch.long, device=device
    )
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `conda run -n tabzz python -m pytest tests/test_regression_data.py -v`
Expected: PASS. If `Prior.sanity_check` rejects continuous y on all 10 retries
(returns the fallback), the first test's `unique(y).numel() > 10` will fail —
in that case inspect `sanity_check`; it checks feature/label validity, and
continuous y should pass. Do **not** edit `third_party/`; if it genuinely
rejects regression, gate the sanity check in the adapter (skip the label-balance
portion when `task == "regression"`).

- [ ] **Step 6: Commit**

```bash
git add src/tabzz/interfaces/dataset.py src/tabzz/adapters/scm_factory.py tests/test_regression_data.py
git commit -m "feat(d2): continuous-target regression data path via num_classes=0"
```

---

## Task S2: Median-anchored monotone quantile head

**Files:**
- Create: `src/tabzz/losses/monotone_head.py`
- Test: `tests/test_monotone_head.py`

- [ ] **Step 1: Write the failing test (head math only — no TabICL)**

```python
# tests/test_monotone_head.py
import torch
from tabzz.losses.monotone_head import MonotoneQuantileHead


def test_output_shape():
    head = MonotoneQuantileHead(d_model=16, num_quantiles=999)
    src = torch.randn(4, 5, 16)        # (B, M, d_model)
    q = head(src)
    assert q.shape == (4, 5, 999)


def test_monotone_under_random_weights():
    torch.manual_seed(0)
    head = MonotoneQuantileHead(d_model=16, num_quantiles=99)
    for p in head.parameters():       # randomize away from init
        torch.nn.init.normal_(p, std=2.0)
    q = head(torch.randn(8, 3, 16))
    diffs = q[..., 1:] - q[..., :-1]
    assert (diffs >= -1e-6).all()      # non-decreasing => crossing rate 0


def test_crossing_rate_is_zero():
    head = MonotoneQuantileHead(d_model=8, num_quantiles=999)
    q = head(torch.randn(16, 4, 8))
    crossings = (q[..., 1:] < q[..., :-1]).float().mean()
    assert crossings.item() == 0.0


def test_median_recovered_at_center():
    head = MonotoneQuantileHead(d_model=8, num_quantiles=99)
    src = torch.randn(2, 3, 8)
    q = head(src)
    center = (99 - 1) // 2             # index of the median quantile
    # at the center index the value equals the head's median branch exactly
    assert torch.allclose(q[..., center], head.last_median.squeeze(-1), atol=1e-6)


def test_gradient_flows_to_all_increments():
    head = MonotoneQuantileHead(d_model=8, num_quantiles=99)
    src = torch.randn(2, 3, 8, requires_grad=True)
    head(src).sum().backward()
    assert src.grad is not None and torch.isfinite(src.grad).all()
    assert (src.grad.abs().sum(dim=(0, 1)) > 0).all()


def test_requires_odd_quantiles():
    import pytest
    with pytest.raises(ValueError):
        MonotoneQuantileHead(d_model=8, num_quantiles=100)


def test_device_move():
    head = MonotoneQuantileHead(d_model=8, num_quantiles=99).to("cpu")
    q = head(torch.randn(2, 3, 8))
    assert q.device.type == "cpu"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `conda run -n tabzz python -m pytest tests/test_monotone_head.py -v`
Expected: FAIL — `No module named 'tabzz.losses.monotone_head'`.

- [ ] **Step 3: Implement the head**

```python
# src/tabzz/losses/monotone_head.py
import torch
from torch import Tensor, nn


class MonotoneQuantileHead(nn.Module):
    """Median-anchored, structurally non-crossing quantile head (paper §8).

    Predicts the median quantile (τ = ½, exact since num_quantiles is odd) plus
    non-negative softplus increments accumulated *outward* from the median —
    subtracted below, added above — so the output is non-decreasing along the
    quantile axis by construction (crossing rate ≡ 0). Accumulation depth is
    halved vs. cumulating from the bottom. Drop-in replacement for TabICL's
    independent-quantile `ICLearning.decoder`.

    Args:
        d_model: Input feature dimension of the ICL representation.
        num_quantiles: Number of quantile levels. Must be odd so the median is
            an exact level.
        hidden_mult: Width multiplier of the trunk hidden layer.

    Raises:
        ValueError: If num_quantiles is even.
    """

    def __init__(self, d_model: int, num_quantiles: int = 999, hidden_mult: int = 2) -> None:
        super().__init__()
        if num_quantiles % 2 == 0:
            raise ValueError(f"num_quantiles must be odd, got {num_quantiles}")
        self.num_quantiles = num_quantiles
        self.half = (num_quantiles - 1) // 2
        self.trunk = nn.Sequential(
            nn.Linear(d_model, d_model * hidden_mult),
            nn.GELU(),
        )
        # outputs: 1 median + `half` below-increments + `half` above-increments
        self.proj = nn.Linear(d_model * hidden_mult, 1 + 2 * self.half)
        self.last_median: Tensor | None = None  # set in forward, for tests/inspection

    def forward(self, src: Tensor) -> Tensor:
        """Map ICL representations to monotone quantiles.

        Args:
            src: Representation of shape (..., d_model).

        Returns:
            Quantiles of shape (..., num_quantiles), non-decreasing along the
            last axis.
        """
        raw = self.proj(self.trunk(src))                       # (..., 1 + 2*half)
        median = raw[..., :1]                                  # (..., 1)
        below = nn.functional.softplus(raw[..., 1 : 1 + self.half])   # (..., half)
        above = nn.functional.softplus(raw[..., 1 + self.half :])     # (..., half)

        down = median - torch.cumsum(below, dim=-1)            # (..., half), below median
        up = median + torch.cumsum(above, dim=-1)              # (..., half), above median
        down_asc = torch.flip(down, dims=[-1])                 # ascending toward median

        self.last_median = median
        return torch.cat([down_asc, median, up], dim=-1)       # (..., num_quantiles)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `conda run -n tabzz python -m pytest tests/test_monotone_head.py -v`
Expected: PASS (all 7).

- [ ] **Step 5: Commit**

```bash
git add src/tabzz/losses/monotone_head.py tests/test_monotone_head.py
git commit -m "feat(d2): median-anchored monotone quantile head (no crossing by construction)"
```

### Task S2b: Install the head into TabICL via the adapter

**Files:**
- Create: `src/tabzz/adapters/tabicl_head.py`
- Modify: `src/tabzz/config/base.py`, `src/tabzz/adapters/tabicl_model.py`
- Test: `tests/test_tabicl_head.py`

- [ ] **Step 1: Write the failing integration test**

```python
# tests/test_tabicl_head.py
import torch
from tabzz.config.base import ModelConfig
from tabzz.adapters.tabicl_model import TabICLModel
from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.losses.monotone_head import MonotoneQuantileHead


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _reg_batch(B=2, T=24, H=8, train_n=16):
    return SyntheticBatch(
        X=torch.randn(B, T, H, device=DEVICE),
        y=torch.randn(B, T, device=DEVICE),        # continuous targets
        d=torch.full((B,), H, dtype=torch.long, device=DEVICE),
        seq_lens=torch.full((B,), T, dtype=torch.long, device=DEVICE),
        train_sizes=torch.full((B,), train_n, dtype=torch.long, device=DEVICE),
        task="regression",
    )


def test_regression_model_uses_monotone_head():
    cfg = ModelConfig.tiny()
    cfg.task = "regression"
    model = TabICLModel(cfg, device=DEVICE)
    assert isinstance(model.module.icl_predictor.decoder, MonotoneQuantileHead)


def test_forward_train_emits_monotone_quantiles():
    cfg = ModelConfig.tiny()
    cfg.task = "regression"
    model = TabICLModel(cfg, device=DEVICE)
    q = model.forward_train(_reg_batch())          # (B, test_size, num_quantiles)
    assert q.shape[0] == 2 and q.shape[-1] == cfg.num_quantiles
    diffs = q[..., 1:] - q[..., :-1]
    assert (diffs >= -1e-5).all()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `conda run -n tabzz python -m pytest tests/test_tabicl_head.py -v`
Expected: FAIL — `ModelConfig` has no field `task` / `num_quantiles`.

- [ ] **Step 3: Extend ModelConfig**

In `src/tabzz/config/base.py`, add two fields to `ModelConfig` (defaults keep
classification behaviour for every existing caller):

```python
@dataclass
class ModelConfig:
    """TabICL model architecture hyperparameters."""

    max_classes: int = 10
    task: str = "classification"   # "classification" | "regression"
    num_quantiles: int = 999       # used only when task == "regression"
    embed_dim: int = 128
    # ... rest unchanged
```

- [ ] **Step 4: Implement the adapter override**

```python
# src/tabzz/adapters/tabicl_head.py
from tabzz.losses.monotone_head import MonotoneQuantileHead

# vendored TabICL is reached only here, never edited (Adapter seam).


def install_monotone_head(module) -> None:
    """Replace TabICL's independent-quantile decoder with the monotone head.

    TabICL's `ICLearning.decoder` is an `nn.Sequential(Linear(d_model, 2*d_model),
    GELU, Linear(2*d_model, num_quantiles))` that emits independent (crossable)
    quantiles. This swaps it in-place for `MonotoneQuantileHead`, which is
    non-crossing by construction. The new head is placed on the module's device.

    Args:
        module: A TabICL `nn.Module` built with `max_classes=0` (regression).

    Raises:
        ValueError: If the module is not in regression mode (no quantile decoder).
    """
    if getattr(module, "max_classes", None) != 0:
        raise ValueError("install_monotone_head requires a regression TabICL (max_classes=0)")
    decoder = module.icl_predictor.decoder
    d_model = decoder[0].in_features
    num_quantiles = decoder[-1].out_features
    device = next(module.parameters()).device
    module.icl_predictor.decoder = MonotoneQuantileHead(d_model, num_quantiles).to(device)
```

- [ ] **Step 5: Wire it into TabICLModel**

In `src/tabzz/adapters/tabicl_model.py`, build TabICL in regression mode when
`cfg.task == "regression"` and install the head. In `__init__`, replace the
`max_classes=cfg.max_classes` argument and add the install call after
construction:

```python
from tabzz.adapters.tabicl_head import install_monotone_head
# ...
        is_regression = cfg.task == "regression"
        self.module = TabICL(
            max_classes=0 if is_regression else cfg.max_classes,
            num_quantiles=cfg.num_quantiles,
            embed_dim=cfg.embed_dim,
            # ... rest unchanged, keep col_feature_group=False ...
        ).to(self.device)
        if is_regression:
            install_monotone_head(self.module)
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `conda run -n tabzz python -m pytest tests/test_tabicl_head.py tests/test_adapters.py -v`
Expected: PASS. `test_adapters.py` (classification) must still pass — the
regression branch is gated on `cfg.task`.

- [ ] **Step 7: Commit**

```bash
git add src/tabzz/adapters/tabicl_head.py src/tabzz/adapters/tabicl_model.py src/tabzz/config/base.py tests/test_tabicl_head.py
git commit -m "feat(d2): swap TabICL decoder for monotone head in regression mode"
```

---

## Task S3: CRPS loss (trapezoid pinball)

**Files:**
- Create: `src/tabzz/losses/crps.py`
- Test: `tests/test_crps.py`

**Decision (plan-code-v2 §0.4):** reimplement, do not wrap. CRPS is plain torch,
~3.6× faster than the vendored analytic version, numerically identical on the
999-grid. `CRPSLoss` is a plain class (like `NLLLoss`), not an `nn.Module`, so the
τ-grid is stored as a tensor and moved with `.to(device)` inside `__call__`
(mirrors `NLLLoss` moving `y`). The ridge term (paper §9 Cramér variant) is **out
of Phase 0 scope** — `eta=0` un-ridged CRPS is the headline path and the tilt
reward; `eta>0` raises `NotImplementedError` pending the §9 read.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_crps.py
import torch
from tabzz.losses.crps import CRPSLoss, crps_from_quantiles, crps_scorer
from tabzz.interfaces.scoring import ScoringRule
from tabzz.interfaces.dataset import SyntheticBatch


def _crps_brute(q, y):
    # Energy form on the quantile sample: E|Z-y| - 0.5 E|Z-Z'|
    m = q.shape[-1]
    term1 = (q - y.unsqueeze(-1)).abs().mean(dim=-1)
    z = q.unsqueeze(-1)
    zp = q.unsqueeze(-2)
    term2 = 0.5 * (z - zp).abs().mean(dim=(-1, -2))
    return term1 - term2


def _make_reg_batch(B=3, T=20, m=99, train_n=14):
    q = torch.cumsum(torch.rand(B, T - train_n, m) + 0.1, dim=-1)  # monotone preds
    y = torch.randn(B, T)
    batch = SyntheticBatch(
        X=torch.randn(B, T, 4),
        y=y,
        d=torch.full((B,), 4, dtype=torch.long),
        seq_lens=torch.full((B,), T, dtype=torch.long),
        train_sizes=torch.full((B,), train_n, dtype=torch.long),
        task="regression",
    )
    return q, batch


def test_crps_loss_is_scoring_rule():
    loss = CRPSLoss(num_quantiles=99)
    assert isinstance(loss, ScoringRule)
    assert loss.is_strictly_proper is True


def test_crps_shape_and_nonneg():
    q, batch = _make_reg_batch()
    loss = CRPSLoss(num_quantiles=99)
    out = loss(q, batch)
    assert out.shape == (3,)
    assert (out >= 0).all()


def test_crps_sharp_at_truth_is_near_zero():
    # all quantiles equal the true value => CRPS 0
    B, M, m = 2, 4, 99
    y_val = 1.234
    q = torch.full((B, M, m), y_val)
    tau = torch.linspace(0, 1, m + 2)[1:-1]
    y = torch.full((B, M), y_val)
    crps = crps_from_quantiles(q, y, tau)
    assert crps.abs().max().item() < 1e-5


def test_crps_matches_energy_form():
    torch.manual_seed(0)
    B, M, m = 2, 3, 199
    q = torch.cumsum(torch.rand(B, M, m) + 0.05, dim=-1)
    y = torch.randn(B, M)
    tau = torch.linspace(0, 1, m + 2)[1:-1]
    approx = crps_from_quantiles(q, y, tau)
    brute = _crps_brute(q, y)
    assert torch.allclose(approx, brute, rtol=0.05, atol=0.02)


def test_crps_backprops_to_quantiles():
    B, M, m = 2, 3, 99
    q = torch.cumsum(torch.rand(B, M, m) + 0.05, dim=-1).requires_grad_(True)
    y = torch.randn(B, M)
    tau = torch.linspace(0, 1, m + 2)[1:-1]
    crps_from_quantiles(q, y, tau).sum().backward()
    assert q.grad is not None and (q.grad.abs().sum() > 0)


def test_crps_scorer_matches_torch():
    import numpy as np
    torch.manual_seed(0)
    m = 99
    q = torch.cumsum(torch.rand(5, m) + 0.05, dim=-1)
    y = torch.randn(5)
    tau = torch.linspace(0, 1, m + 2)[1:-1]
    torch_val = crps_from_quantiles(q, y, tau).numpy()
    np_val = crps_scorer(q.numpy(), y.numpy(), tau.numpy())
    assert np.allclose(torch_val, np_val, atol=1e-5)


def test_ridge_not_implemented():
    import pytest
    with pytest.raises(NotImplementedError):
        CRPSLoss(num_quantiles=99, eta=0.1)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `conda run -n tabzz python -m pytest tests/test_crps.py -v`
Expected: FAIL — `No module named 'tabzz.losses.crps'`.

- [ ] **Step 3: Implement CRPS**

```python
# src/tabzz/losses/crps.py
import numpy as np
import torch
from torch import Tensor

from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.interfaces.loss import Loss


def pinball(q: Tensor, y: Tensor, tau: Tensor) -> Tensor:
    """Pinball (quantile) loss at each level.

    pinball_τ(q, y) = (y − q)·(τ − 1{y < q}).

    Args:
        q: Predicted quantiles, shape (..., m).
        y: Targets, shape (...).
        tau: Quantile levels, shape (m,).

    Returns:
        Per-level pinball loss, shape (..., m), non-negative.
    """
    diff = y.unsqueeze(-1) - q                         # (..., m)
    return diff * (tau - (diff < 0).to(q.dtype))


def crps_from_quantiles(q: Tensor, y: Tensor, tau: Tensor) -> Tensor:
    """CRPS as twice the integral of the pinball loss over τ (trapezoid).

    CRPS = 2 ∫₀¹ pinball_τ dτ  (Laio & Tamea 2007; Gneiting & Ranjan 2011).
    Separable across levels — it does NOT prevent crossing; the monotone head
    does. Near-equivalent to TabICL v2's 999-level pinball objective.

    Args:
        q: Predicted quantiles, shape (..., m).
        y: Targets, shape (...).
        tau: Quantile levels, shape (m,), ascending in (0, 1).

    Returns:
        CRPS per element, shape (...), non-negative.
    """
    return 2.0 * torch.trapz(pinball(q, y, tau), tau, dim=-1)


def crps_scorer(q: np.ndarray, y: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """NumPy mirror of `crps_from_quantiles` for sklearn baselines.

    Args:
        q: Predicted quantiles, shape (..., m).
        y: Targets, shape (...).
        tau: Quantile levels, shape (m,).

    Returns:
        CRPS per element, shape (...).
    """
    return crps_from_quantiles(
        torch.as_tensor(q, dtype=torch.float32),
        torch.as_tensor(y, dtype=torch.float32),
        torch.as_tensor(tau, dtype=torch.float32),
    ).numpy()


class CRPSLoss(Loss):
    """Per-dataset mean CRPS over test rows (unreduced).

    Consumes the monotone head's quantiles `(B, M, m)` and continuous test
    targets from `batch.y`. Returns mean CRPS per dataset, shape (B,). The
    un-ridged form (eta=0) is both the training loss and the tilt reward.

    Args:
        num_quantiles: Number of quantile levels (must match the head).
        eta: Cramér ridge weight (paper §9). Only eta=0 is implemented in
            Phase 0.

    Raises:
        NotImplementedError: If eta > 0 (ridge deferred to the §9 read).
    """

    is_strictly_proper = True

    def __init__(self, num_quantiles: int = 999, eta: float = 0.0) -> None:
        if eta != 0.0:
            raise NotImplementedError("Cramér ridge (eta>0) deferred to paper §9 (S3 follow-up)")
        self.eta = eta
        self.tau = torch.linspace(0.0, 1.0, num_quantiles + 2)[1:-1]  # (m,)

    def __call__(self, prediction: Tensor, batch: SyntheticBatch) -> Tensor:
        """Compute per-dataset mean CRPS over test rows.

        Args:
            prediction: Monotone quantiles, shape (B, test_size, num_quantiles).
            batch: SyntheticBatch with continuous test targets in `y`.

        Returns:
            Per-dataset mean CRPS, shape (B,). No reduction across datasets.
        """
        B, test_size, _ = prediction.shape
        train_size = int(batch.train_sizes.min().item())
        y_test = batch.y[:, train_size : train_size + test_size].to(prediction.device)
        tau = self.tau.to(prediction.device)
        per_row = crps_from_quantiles(prediction, y_test, tau)  # (B, test_size)
        return per_row.mean(dim=1)                              # (B,)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `conda run -n tabzz python -m pytest tests/test_crps.py -v`
Expected: PASS (all 7). If `test_crps_matches_energy_form` is flaky at the
tolerance, raise `m` in that test (the trapezoid→energy agreement tightens with
more levels); do not loosen below `rtol=0.05`.

- [ ] **Step 5: Commit**

```bash
git add src/tabzz/losses/crps.py tests/test_crps.py
git commit -m "feat(d2): trapezoid-pinball CRPS loss + numpy scorer (un-ridged)"
```

---

## Task S4: Loss registry

**Files:**
- Create: `src/tabzz/losses/registry.py`
- Test: `tests/test_registry.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_registry.py
import pytest
from tabzz.losses.registry import make_loss
from tabzz.losses.nll import NLLLoss
from tabzz.losses.crps import CRPSLoss


def test_make_nll():
    assert isinstance(make_loss("nll"), NLLLoss)


def test_make_crps_with_kwargs():
    loss = make_loss("crps", num_quantiles=99)
    assert isinstance(loss, CRPSLoss)
    assert loss.tau.shape == (99,)


def test_unknown_name_raises():
    with pytest.raises(ValueError):
        make_loss("does-not-exist")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `conda run -n tabzz python -m pytest tests/test_registry.py -v`
Expected: FAIL — `No module named 'tabzz.losses.registry'`.

- [ ] **Step 3: Implement the registry**

```python
# src/tabzz/losses/registry.py
from tabzz.interfaces.loss import Loss
from tabzz.losses.crps import CRPSLoss
from tabzz.losses.nll import NLLLoss


def make_loss(name: str, **kwargs) -> Loss:
    """Construct a loss by name.

    Args:
        name: "nll" or "crps".
        **kwargs: Forwarded to the loss constructor (e.g. num_quantiles, eta
            for "crps").

    Returns:
        The constructed Loss.

    Raises:
        ValueError: If name is not a registered loss.
    """
    if name == "nll":
        return NLLLoss(**kwargs)
    if name == "crps":
        return CRPSLoss(**kwargs)
    raise ValueError(f"Unknown loss '{name}'. Choose from: 'nll', 'crps'.")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `conda run -n tabzz python -m pytest tests/test_registry.py -v`
Expected: PASS (all 3).

- [ ] **Step 5: Run the full suite + commit**

```bash
conda run -n tabzz python -m pytest tests/ -v
git add src/tabzz/losses/registry.py tests/test_registry.py
git commit -m "feat(d2): loss registry (nll|crps)"
```

Expected: the full suite (49 prior + new Phase 0 tests) is green.

---

## Self-Review (run after implementing)

1. **Spec coverage** — S1 ScoringRule ✓, S2 monotone head + adapter ✓, S3 CRPS ✓,
   S4 registry ✓, S0 regression data ✓ (S5 ordinal is optional, not in Phase 0).
2. **Type consistency** — `crps_from_quantiles(q, y, tau)` signature is identical in
   S3 impl, the S3 tests, and the energy-form reference; `MonotoneQuantileHead(d_model,
   num_quantiles)` identical in S2 and S2b; `make_loss(name, **kwargs)` matches S4 tests.
3. **Decisions honored** — no `ModelOutput`; `ScoringRule` is a `runtime_checkable`
   Protocol; CRPS reimplemented (not wrapped); ridge deferred; head swaps
   `ICLearning.decoder`; `task` flows config → model → batch → loss.

## Out of scope (deferred)
- Ridge / Cramér variant (paper §9) — gated on the §9 read; `eta>0` raises today.
- `OracleBaseline` creation + `scoring_rule` wiring — Phase 1 P3.
- Routing the loss through the saddle/round schemes — Phase 1 P2 / Phase 2 C5.
- `losses/ordinal.py` (S5) — optional curriculum, off the headline path.
