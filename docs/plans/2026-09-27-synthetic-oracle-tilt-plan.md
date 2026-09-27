# Synthetic Oracle-Regret Tilt Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Continue training the released TabICL-v2 on synthetic data only, and compare two
arms: uniform weights, and weights tilted by regret against a cause-conditional oracle, a
reference computed from the generator's own noise re-draws.

**Architecture:**
- The synthetic prior can attach M independent re-draws of each target (`SyntheticBatch.y_oracle`).
  They are obtained by re-running the generator's noise with causes, weights, trees and column
  choice fixed.
- A new `OracleMCBaseline` scores those draws with the fair ensemble CRPS and plugs into the
  existing `RegretReward` / SNIS tilt unchanged.
- Eval gains calibration columns.
- Two configs (uniform, tilt), a probe script and a box queue script drive the runs.

**Tech Stack:** Python 3.13, PyTorch 2.10, vendored TabICL prior (via `src/tabzz/adapters/` only),
scikit-learn trees, pytest.

**Spec:** `docs/design/2026-09-27-synthetic-oracle-tilt-design.md`

## Global Constraints

- Python 3.13 syntax: `X | Y`, `list[X]`, `dict[K, V]`; **never** `from __future__ import annotations`.
- Google-style docstrings (Args / Returns / Raises, 4-space indent). Comments only for a non-obvious WHY.
- **Never edit `third_party/`.** Only files under `src/tabzz/adapters/` may `import tabicl` / `from tabicl`.
- `Loss.__call__` returns unreduced `(B,)`; no `.mean()` over datasets inside a Loss.
- Always split train/test rows with `train_sizes.min()`.
- Tests are CPU-only and cheap (seconds). GPU and real-scale checks are one-off probe scripts, never tests.
- Line length 100 (ruff). Run `conda run -n tabzz ruff check <files>` before each commit.
- Commit messages: no `Co-Authored-By` lines (user rule).
- Work in the worktree `C:\D\Side Projects\TabZZ-fix-d1-audit` on branch `fix/d1-audit`. The conda
  env's editable install points at the *main* checkout, so every test run must put the
  worktree first on `PYTHONPATH`. Run tests from PowerShell:

  ```powershell
  Set-Location "C:\D\Side Projects\TabZZ-fix-d1-audit"
  $env:PYTHONPATH = "C:\D\Side Projects\TabZZ-fix-d1-audit\src;C:\D\Side Projects\TabZZ-fix-d1-audit"
  conda run -n tabzz python -m pytest <tests> -q -p no:cacheprovider
  ```
  Below, `TEST <tests>` means exactly that command.

## Rulings made while planning (deviations from the spec text, already reflected in the spec)

- M (oracle draws per row) is one value for MLP and tree datasets, because a batch holds one
  `(B, T, M)` tensor. The default is 64; the probe may lower it.
- The realized dataset is a separate draw 0, and oracle draws are 1..M, so they are
  independent of y. Including draw 0 would bias ℓ_orc low.
- The oracle-on path consumes random numbers differently from the upstream `scm()` call, so for
  the same seed, oracle-on datasets differ from oracle-off ones. Both arms run oracle-on, so
  their data is identical. The oracle-off path must stay bit-identical to today's (Task 3,
  golden check).
- There is no generator-splitting fix: code reading shows the uniform and tilt arms already
  consume the shared generator identically. Task 5 pins this with a test. If that test fails
  on today's code, stop and report: the spec's premise is then wrong.
- Default dataset length is 512 (16 × 512 rows ≈ the attention memory of the 4 × 1024 full-FT
  runs that peaked at 13–17 GB on the 24 GB A30). The probe checks 1024.

## Review Focus

1. **Cross-fitting drops or misaligns `y_oracle`.** `split_query_rows` must slice `y_oracle`
   with the same row indices as `y`. Test: Task 3,
   `test_split_query_rows_keeps_oracle_aligned`.
2. **Degenerate or fallback datasets carry NaN oracle draws.** They must give `valid=False`,
   g = 0, and a finite reference, never NaN in the loss. Test: Task 4,
   `test_invalid_when_oracle_draws_non_finite`.
3. **Tree datasets refit their trees on every call**, which would silently change the
   function. Test: Task 2, `test_tree_fits_each_layer_once`.
4. **The oracle-off path changes**, which would silently shift every existing synthetic run.
   Check: Task 3, golden checksum before and after the refactor.
5. **A batch without oracle draws** (real or replay prior, or `oracle_samples=0`) reaches
   `OracleMCBaseline`. It must fail with a clear message, not an AttributeError. Test: Task
   4, `test_raises_without_oracle_draws`.

---

### Task 1: Fair ensemble CRPS

**Files:**
- Modify: `src/tabzz/losses/crps.py` (append a function)
- Test: `tests/test_crps_ensemble.py` (create)

**Interfaces:**
- Produces: `crps_ensemble(samples: Tensor, y: Tensor) -> Tensor`. `samples` has shape `(..., M)`
  and `y` has shape `(...)`; returns `(...)`. Raises `ValueError` if M < 2.

- [ ] **Step 1: Write the failing tests**

```python
"""Fair (unbiased) ensemble CRPS: the oracle reference's estimator."""

import math

import pytest
import torch
from torch.distributions import Normal

from tabzz.losses.crps import crps_ensemble, crps_from_quantiles

_N = Normal(0.0, 1.0)


def _gauss_crps(y: torch.Tensor) -> torch.Tensor:
    return y * (2 * _N.cdf(y) - 1) + 2 * torch.exp(_N.log_prob(y)) - 1 / math.sqrt(math.pi)


def test_matches_closed_form_gaussian_for_large_ensembles():
    torch.manual_seed(0)
    y = torch.tensor([-2.0, -0.5, 0.0, 0.3, 1.7])
    got = crps_ensemble(torch.randn(5, 20000), y)
    assert torch.allclose(got, _gauss_crps(y), atol=0.03)


def test_is_unbiased_for_tiny_ensembles():
    # The biased (1/2M²) form is off by ~0.14 at M=4; the fair form is unbiased.
    torch.manual_seed(0)
    y = torch.full((2000,), 0.3)
    got = crps_ensemble(torch.randn(2000, 4), y).mean()
    assert abs(float(got) - float(_gauss_crps(torch.tensor(0.3)))) < 0.03


def test_degenerate_ensemble_is_absolute_error():
    samples = torch.full((3, 8), 2.0)
    y = torch.tensor([2.0, 1.0, 4.5])
    assert torch.allclose(crps_ensemble(samples, y), torch.tensor([0.0, 1.0, 2.5]))


def test_agrees_with_quantile_quadrature():
    torch.manual_seed(0)
    y = torch.tensor([-1.0, 0.2, 2.0])
    tau = torch.linspace(0.0, 1.0, 1001)[1:-1]
    q = _N.icdf(tau).expand(3, -1).unsqueeze(0)
    quad = crps_from_quantiles(q, y.unsqueeze(0), tau)[0]
    assert torch.allclose(crps_ensemble(torch.randn(3, 20000), y), quad, atol=0.03)


def test_rejects_single_member():
    with pytest.raises(ValueError, match="at least 2"):
        crps_ensemble(torch.zeros(4, 1), torch.zeros(4))
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `TEST tests/test_crps_ensemble.py`
Expected: FAIL with `ImportError: cannot import name 'crps_ensemble'`.

- [ ] **Step 3: Implement.** Append to `src/tabzz/losses/crps.py`:

```python
def crps_ensemble(samples: Tensor, y: Tensor) -> Tensor:
    """Fair (unbiased) CRPS of an M-member ensemble, elementwise.

    CRPS_M(y) = mean_j |X_j - y| - 1/(2M(M-1)) sum_{j!=k} |X_j - X_k|. The pairwise
    term is computed in O(M log M) from the sorted members:
    sum_{j,k} |X_j - X_k| = 2 sum_i (2i - M - 1) X_(i), with i 1-based.

    Args:
        samples: (..., M) ensemble members.
        y: (...) realized targets.

    Returns:
        (...) per-element CRPS.

    Raises:
        ValueError: If M < 2.
    """
    m = samples.shape[-1]
    if m < 2:
        raise ValueError(f"the fair ensemble CRPS needs at least 2 members, got {m}")
    xs = samples.sort(dim=-1).values
    i = torch.arange(1, m + 1, dtype=samples.dtype, device=samples.device)
    spread = ((2 * i - m - 1) * xs).sum(dim=-1) / (m * (m - 1))
    return (samples - y.unsqueeze(-1)).abs().mean(dim=-1) - spread
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `TEST tests/test_crps_ensemble.py`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add src/tabzz/losses/crps.py tests/test_crps_ensemble.py
git commit -m "feat(losses): fair ensemble CRPS for the oracle reference"
```

---

### Task 2: Oracle draws from a synthetic generator (adapter)

**Files:**
- Create: `src/tabzz/adapters/oracle_samples.py`
- Test: `tests/test_oracle_samples.py` (create)

**Interfaces:**
- Consumes: `tabzz.adapters.scm_factory._build_scm`, `_force_serial_tree_fits` (existing; tests only).
- Produces:
  - `FitOnceTree(nn.Module)`, with attribute `n_fits: int`.
  - `wrap_trees_fit_once(scm: nn.Module) -> nn.Module`.
  - `sample_with_oracle(scm: nn.Module, n_oracle: int) -> tuple[Tensor, Tensor, Tensor]`,
    returning raw `(X (T, F), y (T,), y_oracle (T, n_oracle))`.
  - `oracle_to_target_space(y_oracle: Tensor, y_raw: Tensor, train_size: int) -> Tensor`,
    returning `(T, M)`.

- [ ] **Step 1: Write the failing tests**

```python
"""Oracle re-draws: fixed causes/weights/trees/columns, fresh noise per draw."""

import torch

from tabzz.adapters.oracle_samples import (
    FitOnceTree,
    oracle_to_target_space,
    sample_with_oracle,
)
from tabzz.adapters.scm_factory import _build_scm, _force_serial_tree_fits
from tabzz.utils.seed import seed_all


def _scm(prior_type: str, **hp):
    return _force_serial_tree_fits(_build_scm(prior_type, hp, seq_len=64, num_features=4, device="cpu"))


def test_mlp_zero_noise_gives_identical_draws():
    seed_all(0)
    X, y, y_orc = sample_with_oracle(_scm("mlp_scm", noise_std=0.0), n_oracle=8)
    assert X.shape == (64, 4) and y.shape == (64,) and y_orc.shape == (64, 8)
    assert torch.allclose(y_orc, y.unsqueeze(-1).expand_as(y_orc), atol=1e-5)


def test_tree_zero_noise_gives_identical_draws():
    seed_all(0)
    X, y, y_orc = sample_with_oracle(_scm("tree_scm", noise_std=0.0), n_oracle=8)
    assert X.shape == (64, 4) and y_orc.shape == (64, 8)
    assert torch.allclose(y_orc, y.unsqueeze(-1).expand_as(y_orc), atol=1e-5)


def test_tree_fits_each_layer_once():
    seed_all(0)
    scm = _scm("tree_scm", noise_std=0.1)
    sample_with_oracle(scm, n_oracle=16)
    wrappers = [m for m in scm.modules() if isinstance(m, FitOnceTree)]
    assert wrappers and all(w.n_fits == 1 for w in wrappers)


def test_noise_makes_draws_differ():
    seed_all(0)
    _, _, y_orc = sample_with_oracle(_scm("mlp_scm", noise_std=0.1), n_oracle=16)
    assert float(y_orc.std(dim=-1).mean()) > 0.0


def test_non_causal_mlp_runs():
    seed_all(0)
    X, y, y_orc = sample_with_oracle(_scm("mlp_scm", noise_std=0.1, is_causal=False), n_oracle=4)
    assert X.shape[0] == 64 and y_orc.shape == (64, 4) and torch.isfinite(y_orc).all()


def test_target_space_standardizes_by_context():
    torch.manual_seed(0)
    y_raw = 3.0 + 2.0 * torch.randn(64)
    z = oracle_to_target_space(y_raw.unsqueeze(-1), y_raw, train_size=32)[:, 0]
    assert abs(float(z[:32].mean())) < 1e-5
    assert abs(float(z[:32].std(unbiased=False)) - 1.0) < 1e-4
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `TEST tests/test_oracle_samples.py`
Expected: FAIL with `ModuleNotFoundError: No module named 'tabzz.adapters.oracle_samples'`.

- [ ] **Step 3: Implement** `src/tabzz/adapters/oracle_samples.py`:

```python
"""Oracle draws for a synthetic dataset: the generator's own noise, re-drawn.

The cause-conditional oracle (design 2026-09-27, §3) is the law of y given the dataset's
root causes and generator. It is estimated by re-running every GaussianNoise layer with
the causes, weights, trees and column choice held fixed. Draw 0 is the realized dataset;
draws 1..M are the oracle ensemble, so they are independent of the realized y.
"""

import random

import numpy as np
import torch
import torch.nn as nn

# vendored TabICL types reached only here (Adapter seam).
from tabicl.prior._reg2cls import torch_nanstd
from tabicl.prior._tree_scm import TreeLayer
from torch import Tensor


class FitOnceTree(nn.Module):
    """TreeLayer that fits on its first call only; later calls just predict.

    Upstream ``TreeLayer.forward`` refits on random targets at every call, so re-running it
    would change the function, not only the noise. Accepts (T, d) or (D, T, d) inputs; a
    batched first call fits on draw 0, which is what the upstream forward would have seen.

    Args:
        layer: The wrapped upstream TreeLayer.
    """

    def __init__(self, layer: TreeLayer) -> None:
        super().__init__()
        self.layer = layer
        self.n_fits = 0

    def forward(self, X: Tensor) -> Tensor:
        """Fit once (on draw 0), then predict every draw in one call.

        Args:
            X: (T, d) or (D, T, d) inputs.

        Returns:
            (T, out_dim) or (D, T, out_dim) outputs.
        """
        lead = X.shape[:-1]
        if self.n_fits == 0:
            fit_X = (X[0] if X.dim() == 3 else X).nan_to_num(0.0).cpu()
            y_fake = np.random.randn(fit_X.shape[0], self.layer.out_dim)
            self.layer.model.fit(fit_X, y_fake)
            self.n_fits += 1
        flat = X.reshape(-1, X.shape[-1]).nan_to_num(0.0).cpu()
        out = torch.tensor(
            self.layer.model.predict(flat), dtype=torch.float, device=self.layer.device
        )
        return out.reshape(*lead, self.layer.out_dim)


def wrap_trees_fit_once(scm: nn.Module) -> nn.Module:
    """Replace every TreeLayer in ``scm.layers`` with a FitOnceTree (no-op for MLPSCM).

    Args:
        scm: An un-run MLPSCM or TreeSCM.

    Returns:
        The same module, mutated in place.
    """
    for i, layer in enumerate(scm.layers):
        if isinstance(layer, TreeLayer):
            scm.layers[i] = FitOnceTree(layer)
        elif isinstance(layer, nn.Sequential):
            for j, sub in enumerate(layer):
                if isinstance(sub, TreeLayer):
                    layer[j] = FitOnceTree(sub)
    return scm


def sample_with_oracle(scm: nn.Module, n_oracle: int) -> tuple[Tensor, Tensor, Tensor]:
    """Draw one dataset plus ``n_oracle`` independent re-draws of its target (raw space).

    Mirrors ``MLPSCM.forward`` / ``TreeSCM.forward`` (same layer walk and ``handle_outputs``
    column choice, computed once), with the noise layers run on 1 + n_oracle stacked draws.

    Args:
        scm: An un-run MLPSCM or TreeSCM with a single output.
        n_oracle: Number of oracle draws (>= 2).

    Returns:
        X: (T, num_features) features of the realized draw.
        y: (T,) realized target. As upstream, a NaN draw becomes X = 0, y = -100.
        y_oracle: (T, n_oracle) oracle draws of y; all NaN when the realized draw was NaN.
            Other non-finite values are kept for the caller to mask.

    Raises:
        ValueError: If n_oracle < 2 or the SCM has more than one output.
    """
    if n_oracle < 2:
        raise ValueError(f"n_oracle must be >= 2, got {n_oracle}")
    if scm.num_outputs != 1:
        raise ValueError(f"single-output SCMs only, got num_outputs={scm.num_outputs}")
    wrap_trees_fit_once(scm)
    causes = scm.xsampler.sample()
    h = scm.layers[0](causes)
    h = h.unsqueeze(0).expand(n_oracle + 1, *h.shape).contiguous()
    outs = []
    for layer in scm.layers[1:]:
        h = layer(h)
        outs.append(h)

    if scm.is_causal:
        flat = torch.cat(outs, dim=-1)
        width = flat.shape[-1]
        if scm.in_clique:
            start = random.randint(0, width - scm.num_outputs - scm.num_features)
            perm = start + torch.randperm(scm.num_outputs + scm.num_features, device=flat.device)
        else:
            perm = torch.randperm(width - 1, device=flat.device)
        idx_x = perm[scm.num_outputs : scm.num_outputs + scm.num_features]
        idx_y = list(range(-scm.num_outputs, 0)) if scm.y_is_effect else perm[: scm.num_outputs]
        if scm.sort_features:
            idx_x, _ = torch.sort(idx_x)
        X = flat[0][:, idx_x]
        y_all = flat[:, :, idx_y][..., 0]
    else:
        X = causes
        y_all = outs[-1][..., 0]

    y, y_oracle = y_all[0], y_all[1:].T.contiguous()
    if torch.isnan(X).any() or torch.isnan(y).any():
        X = torch.zeros_like(X)
        y = torch.full_like(y, -100.0)
        y_oracle = torch.full_like(y_oracle, float("nan"))
    return X, y, y_oracle


def oracle_to_target_space(y_oracle: Tensor, y_raw: Tensor, train_size: int) -> Tensor:
    """Map raw oracle draws into the training target space of the realized y.

    Applies the two affines the generator applies to y, both fitted on the *realized* y:
    Reg2Cls ``standard_scaling`` (all-row nanmean / nanstd with ddof=1, clipped to ±100),
    then ``restandardize_by_train`` (context-row mean / population std).

    Args:
        y_oracle: (T, M) raw oracle draws.
        y_raw: (T,) raw realized target.
        train_size: Number of context rows.

    Returns:
        (T, M) oracle draws in the same space as the batch's y.
    """
    mean = torch.nanmean(y_raw)
    ddof = 1 if y_raw.shape[0] > 1 else 0
    std = torch_nanstd(y_raw.unsqueeze(-1), dim=0, ddof=ddof).squeeze(-1).clip(min=1e-6)

    def scale(v: Tensor) -> Tensor:
        return torch.clip((v - mean) / std, min=-100.0, max=100.0)

    # restandardize_by_train's affine, fitted on the realized y's context rows.
    ytr = scale(y_raw)[:train_size]
    mu, sd = ytr.mean(), ytr.std(unbiased=False)
    z = scale(y_oracle)
    return z - mu if float(sd) < 1e-6 else (z - mu) / sd
```

Task 3's zero-noise tests check that this mapping reproduces the generator's own y exactly.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `TEST tests/test_oracle_samples.py`
Expected: 6 passed.

- [ ] **Step 5: Commit**

```bash
git add src/tabzz/adapters/oracle_samples.py tests/test_oracle_samples.py
git commit -m "feat(adapters): oracle re-draws of synthetic targets (fit-once trees, fixed causes)"
```

---

### Task 3: Carry oracle draws through the synthetic prior

**Files:**
- Modify: `src/tabzz/interfaces/dataset.py` (new optional field)
- Modify: `src/tabzz/utils/batch_rows.py` (`detach_batch`, `select_query_rows`)
- Modify: `src/tabzz/config/base.py` (`PriorConfig.oracle_samples`)
- Modify: `src/tabzz/adapters/scm_factory.py` (extract helpers; add
  `generate_scm_dataset_with_oracle`)
- Modify: `src/tabzz/adapters/tabicl_prior.py` (`_sample_regression`)
- Test: `tests/test_oracle_prior.py` (create)

**Interfaces:**
- Consumes (Task 2): `sample_with_oracle`, `oracle_to_target_space`.
- Produces:
  - `SyntheticBatch.y_oracle: Tensor | None = None`, shape `(B, T, M)`.
  - `PriorConfig.oracle_samples: int = 0`.
  - `generate_scm_dataset_with_oracle(hp_dict, seq_len, num_features, train_size,
    max_features, device, n_oracle, allow_tree=True, mix_probas=(0.7, 0.3)) ->
    (X, y, d, y_oracle (T, M))`.

- [ ] **Step 1: Record the golden checksum of today's oracle-off prior** (before editing
  anything). Save this as `C:\Users\zanzu\AppData\Local\Temp\golden_prior.py`:

```python
import torch

from tabzz.adapters.tabicl_prior import TabICLPrior
from tabzz.config.base import PriorConfig

p = TabICLPrior(PriorConfig(task="regression", batch_size=4, max_seq_len=64), device="cpu")
b = p.sample(4, generator=torch.Generator().manual_seed(0))
print(f"{float(b.X.double().sum()):.10f} {float(b.y.double().sum()):.10f} {b.d.tolist()}")
```

Run it with the worktree `PYTHONPATH` as in Global Constraints (`conda run -n tabzz python
C:\Users\zanzu\AppData\Local\Temp\golden_prior.py`). Write the printed line down.

- [ ] **Step 2: Write the failing tests** `tests/test_oracle_prior.py`:

```python
"""The synthetic prior carries oracle draws aligned with y (design 2026-09-27, units 2-3)."""

import torch

from tabzz.adapters.scm_factory import generate_scm_dataset_with_oracle
from tabzz.adapters.tabicl_prior import TabICLPrior
from tabzz.config.base import PriorConfig
from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.utils.batch_rows import detach_batch, split_query_rows
from tabzz.utils.seed import seed_all


def _gen(**kw):
    seed_all(0)
    return generate_scm_dataset_with_oracle(
        hp_dict={"noise_std": 0.0}, seq_len=64, num_features=4, train_size=32,
        max_features=6, device="cpu", n_oracle=6, **kw,
    )


def test_zero_noise_oracle_equals_training_target_mlp():
    # Validates the target-space mapping against the generator's own y transform.
    X, y, d, y_orc = _gen(allow_tree=False)
    assert y_orc.shape == (64, 6)
    assert torch.allclose(y_orc, y.unsqueeze(-1).expand_as(y_orc), atol=1e-4)


def test_zero_noise_oracle_equals_training_target_tree():
    X, y, d, y_orc = _gen(mix_probas=(0.0, 1.0))
    assert torch.allclose(y_orc, y.unsqueeze(-1).expand_as(y_orc), atol=1e-4)


def test_prior_attaches_oracle_draws_only_when_asked():
    g = torch.Generator().manual_seed(0)
    on = TabICLPrior(PriorConfig(task="regression", batch_size=2, max_seq_len=48, oracle_samples=4))
    off = TabICLPrior(PriorConfig(task="regression", batch_size=2, max_seq_len=48))
    b_on = on.sample(2, generator=g)
    assert b_on.y_oracle is not None and b_on.y_oracle.shape == (2, 48, 4)
    assert off.sample(2, generator=torch.Generator().manual_seed(0)).y_oracle is None


def _batch_with_oracle() -> SyntheticBatch:
    y = torch.rand(2, 20)
    return SyntheticBatch(
        X=torch.rand(2, 20, 3), y=y, d=torch.full((2,), 3), seq_lens=torch.full((2,), 20),
        train_sizes=torch.full((2,), 8), task="regression",
        y_oracle=y.unsqueeze(-1).expand(2, 20, 5).clone(),
    )


def test_split_query_rows_keeps_oracle_aligned():
    score, loss = split_query_rows(_batch_with_oracle(), torch.Generator().manual_seed(0))
    for part in (score, loss):
        assert part.y_oracle.shape[:2] == part.y.shape
        assert torch.equal(part.y_oracle[..., 0], part.y)


def test_detach_keeps_oracle():
    b = detach_batch(_batch_with_oracle())
    assert b.y_oracle is not None and not b.y_oracle.requires_grad
```

- [ ] **Step 3: Run the tests to verify they fail**

Run: `TEST tests/test_oracle_prior.py`
Expected: FAIL with `ImportError: cannot import name 'generate_scm_dataset_with_oracle'`.

- [ ] **Step 4: Add the batch field.** In `src/tabzz/interfaces/dataset.py`, add after
  `task: str = "classification"`:

```python
    # Regression only: M oracle re-draws of every row's target, (B, T, M), in y's space.
    y_oracle: Tensor | None = None
```

Add `y_oracle: (B, T, M) — optional oracle draws of y (synthetic prior only)` to the class
docstring's Shapes list.

- [ ] **Step 5: Carry it through the row views.** In `src/tabzz/utils/batch_rows.py`:

```python
def detach_batch(batch: SyntheticBatch) -> SyntheticBatch:
    """Return a view of ``batch`` with X, y (and y_oracle) detached from any autograd graph.

    Args:
        batch: A SyntheticBatch, possibly carrying grad to prior parameters.

    Returns:
        The same batch with detached tensors.
    """
    y_oracle = None if batch.y_oracle is None else batch.y_oracle.detach()
    return replace(batch, X=batch.X.detach(), y=batch.y.detach(), y_oracle=y_oracle)
```

In `select_query_rows`, add a keyword to the `replace(...)` call:

```python
        y_oracle=None if batch.y_oracle is None else batch.y_oracle[:, keep],
```

- [ ] **Step 6: Add the config field.** In `PriorConfig` (`src/tabzz/config/base.py`), after
  `synthetic_frac`:

```python
    # Synthetic regression only: attach this many oracle re-draws of each target
    # (SyntheticBatch.y_oracle) for the oracle-regret reward. 0 = off.
    oracle_samples: int = 0
```

- [ ] **Step 7: Refactor `generate_scm_dataset` without changing behaviour, and add the oracle
  variant.** In `src/tabzz/adapters/scm_factory.py`:
  - Move the `params = {...}` dict literal into `_reg2cls_params(seq_len, num_features,
    max_features, num_classes, train_size, device, hp_dict) -> dict`, returning the same dict.
  - Move the post-`scm()` block into `_postprocess(...)` below.
  - Move the zero-dataset fallback into `_fallback_dataset(...)`.
  - Leave `generate_scm_dataset`'s order of random draws unchanged: `num_classes` first, then
    the loop.

```python
def _postprocess(
    X_raw: Tensor, y_raw: Tensor, params: dict, num_features: int, train_size: int,
    device: str, task: str,
) -> tuple[Tensor, Tensor, Tensor] | None:
    """Reg2Cls, drop constant features, sanity-check and restandardize one raw draw.

    Args:
        X_raw: (T, F) raw features.
        y_raw: (T,) raw target.
        params: Reg2Cls params from :func:`_reg2cls_params`.
        num_features: Active features before constant-column removal.
        train_size: Number of context rows.
        device: Torch device string.
        task: "classification" or "regression".

    Returns:
        (X, y, d) as :func:`generate_scm_dataset` returns them, or None if the draw fails
        the sanity check.
    """
    X_raw, y_raw = Reg2Cls(params)(X_raw, y_raw)
    X_b = X_raw.unsqueeze(0)
    y_b = y_raw.unsqueeze(0)
    d_b = torch.tensor([num_features], device=device, dtype=torch.long)
    X_b, d_b = Prior.delete_unique_features(X_b, d_b)
    sane = (d_b > 0).all() and (task == "regression" or Prior.sanity_check(X_b, y_b, train_size))
    if not sane:
        return None
    y_out = y_b.squeeze(0)
    y_out = y_out.float() if task == "regression" else y_out.long()
    if task == "regression":
        y_out = restandardize_by_train(y_out.float(), train_size)
    return X_b.squeeze(0).float(), y_out, d_b.squeeze(0)


def _fallback_dataset(
    seq_len: int, max_features: int, device: str, task: str
) -> tuple[Tensor, Tensor, Tensor]:
    """All-zero dataset returned when every retry failed the sanity check.

    Args:
        seq_len: Rows.
        max_features: Feature width.
        device: Torch device string.
        task: "classification" or "regression".

    Returns:
        (X, y, d) zeros with d = 1.
    """
    X = torch.zeros(seq_len, max_features, device=device)
    y = torch.zeros(
        seq_len, dtype=torch.float32 if task == "regression" else torch.long, device=device
    )
    return X, y, torch.tensor(1, dtype=torch.long, device=device)


def generate_scm_dataset_with_oracle(
    hp_dict: dict,
    seq_len: int,
    num_features: int,
    train_size: int,
    max_features: int,
    device: str,
    n_oracle: int,
    allow_tree: bool = True,
    mix_probas: tuple[float, float] = (0.7, 0.3),
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Regression dataset plus ``n_oracle`` oracle re-draws of its target.

    Same retry loop and post-processing as :func:`generate_scm_dataset`
    (task="regression"), but the dataset comes from ``sample_with_oracle``: draw 0 is the
    realized dataset, and draws 1..M share its causes, weights, trees and columns.

    Args:
        hp_dict: HP values (Python scalars/objects).
        seq_len: Total rows.
        num_features: Active features.
        train_size: Context rows.
        max_features: Padding target for X's last dimension.
        device: Torch device string.
        n_oracle: Oracle draws per row (>= 2).
        allow_tree: If True, TreeSCM datasets are drawn per ``mix_probas``.
        mix_probas: (p_mlp, p_tree).

    Returns:
        X (T, max_features), y (T,), d (scalar), and y_oracle (T, n_oracle) in y's target
        space; y_oracle is all NaN for the fallback zero dataset.
    """
    params = _reg2cls_params(seq_len, num_features, max_features, 0, train_size, device, hp_dict)
    for _ in range(10):
        ptype = _sample_prior_type(allow_tree, False, mix_probas)
        with torch.no_grad(), joblib.parallel_config(backend="threading"):
            scm = _force_serial_tree_fits(_build_scm(ptype, hp_dict, seq_len, num_features, device))
            X_raw, y_raw, y_orc_raw = sample_with_oracle(scm, n_oracle)
        out = _postprocess(X_raw, y_raw, params, num_features, train_size, device, "regression")
        if out is not None:
            return (*out, oracle_to_target_space(y_orc_raw, y_raw, train_size).float())
    X, y, d = _fallback_dataset(seq_len, max_features, device, "regression")
    return X, y, d, torch.full((seq_len, n_oracle), float("nan"), device=device)
```

  Add `from tabzz.adapters.oracle_samples import oracle_to_target_space, sample_with_oracle`
  to the module imports (no cycle: `oracle_samples` imports nothing from `scm_factory`), and
  add `"generate_scm_dataset_with_oracle"` to `__all__`.

- [ ] **Step 8: Use it in the prior.** In `TabICLPrior._sample_regression`
  (`src/tabzz/adapters/tabicl_prior.py`):
  - Change `X_list, y_list, d_list = [], [], []` to add `o_list = []`.
  - Replace the `generate_scm_dataset(...)` call inside the attempt loop with:

```python
                    if cfg.oracle_samples:
                        X, y, d, y_orc = generate_scm_dataset_with_oracle(
                            hp_dict=hps[i], seq_len=seq_len, num_features=nf,
                            train_size=train_size, max_features=cfg.max_features,
                            device=self.device, n_oracle=cfg.oracle_samples,
                        )
                    else:
                        X, y, d = generate_scm_dataset(
                            hp_dict=hps[i], seq_len=seq_len, num_features=nf, train_size=train_size,
                            max_features=cfg.max_features, max_classes=cfg.max_classes,
                            device=self.device, task="regression", allow_tree=True,
                        )
```

  - After `d_list.append(d)`, add `if cfg.oracle_samples: o_list.append(y_orc)`.
  - Add `y_oracle=torch.stack(o_list).to(self.device).float() if o_list else None,` to the
    returned `SyntheticBatch(...)`.
  - Import `generate_scm_dataset_with_oracle` next to `generate_scm_dataset`.
  - The oracle draws keep their NaNs; the baseline masks them (Task 4).

- [ ] **Step 9: Run the new tests and the golden check**

Run: `TEST tests/test_oracle_prior.py` → Expected: 5 passed.
Re-run the Step 1 script → Expected: **the identical line**. If it differs, the refactor changed
the oracle-off path. Fix that before going on.

- [ ] **Step 10: Run the neighbouring suites**

Run: `TEST tests/test_scm_factory.py tests/test_tabicl_prior.py tests/test_unified_scheme.py tests/test_rewards.py`
(skip any file that doesn't exist). Expected: all pass.

- [ ] **Step 11: Commit**

```bash
git add src/tabzz/interfaces/dataset.py src/tabzz/utils/batch_rows.py src/tabzz/config/base.py src/tabzz/adapters/scm_factory.py src/tabzz/adapters/tabicl_prior.py tests/test_oracle_prior.py
git commit -m "feat(prior): synthetic batches can carry oracle re-draws of y (PriorConfig.oracle_samples)"
```

---

### Task 4: `OracleMCBaseline` (the "oracle_mc" reference)

**Files:**
- Create: `src/tabzz/priors/baselines/oracle_mc.py`
- Modify: `src/tabzz/priors/baselines/factory.py`, `src/tabzz/priors/baselines/__init__.py`
- Test: `tests/test_oracle_mc_baseline.py` (create)

**Interfaces:**
- Consumes: `crps_ensemble` (Task 1), `SyntheticBatch.y_oracle` (Task 3).
- Produces:
  - `OracleMCBaseline(scoring_rule)`: `__call__(batch) -> Tensor (B,)`; attribute
    `last_valid: Tensor (B,) bool`.
  - `make_baseline("oracle_mc", loss_fn)`.

- [ ] **Step 1: Write the failing tests**

```python
"""Cause-conditional oracle reference: fair ensemble CRPS of the generator's re-draws."""

import pytest
import torch
from torch.distributions import Normal

from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.losses.crps import crps_ensemble
from tabzz.losses.registry import make_loss
from tabzz.priors.baselines import OracleMCBaseline, make_baseline

_T, _N_CTX = 264, 8


def _batch(y_oracle: torch.Tensor | None, y: torch.Tensor) -> SyntheticBatch:
    B = y.shape[0]
    return SyntheticBatch(
        X=torch.zeros(B, _T, 2), y=y, d=torch.full((B,), 2), seq_lens=torch.full((B,), _T),
        train_sizes=torch.full((B,), _N_CTX), task="regression", y_oracle=y_oracle,
    )


def test_scores_test_rows_with_fair_crps():
    torch.manual_seed(0)
    y, ens = torch.randn(2, _T), torch.randn(2, _T, 16)
    ref = OracleMCBaseline(make_loss("crps", num_quantiles=999))(_batch(ens, y))
    expected = crps_ensemble(ens[:, _N_CTX:], y[:, _N_CTX:]).mean(-1)
    assert torch.allclose(ref, expected)


def test_invalid_when_oracle_draws_non_finite():
    torch.manual_seed(0)
    y, ens = torch.randn(2, _T), torch.randn(2, _T, 16)
    ens[1, -1, 0] = float("nan")
    base = OracleMCBaseline(make_loss("crps", num_quantiles=999))
    ref = base(_batch(ens, y))
    assert base.last_valid.tolist() == [True, False]
    assert torch.isfinite(ref).all() and float(ref[1]) == 0.0


def test_raises_without_oracle_draws():
    base = OracleMCBaseline(make_loss("crps", num_quantiles=999))
    with pytest.raises(ValueError, match="oracle_samples"):
        base(_batch(None, torch.randn(1, _T)))


def test_regret_is_near_zero_for_the_true_law_and_large_for_a_bad_point():
    torch.manual_seed(0)
    loss_fn = make_loss("crps", num_quantiles=999)
    y = torch.randn(1, _T)
    batch = _batch(torch.randn(1, _T, 4000), y)
    ref = OracleMCBaseline(loss_fn)(batch)
    tau = torch.linspace(0.0, 1.0, 1001)[1:-1]
    true_q = Normal(0.0, 1.0).icdf(tau).expand(1, _T - _N_CTX, -1)
    point_q = torch.full((1, _T - _N_CTX, 999), 3.0)
    assert abs(float(loss_fn(true_q, batch) - ref)) < 0.02
    assert float(loss_fn(point_q, batch) - ref) > 0.5


def test_factory_builds_it():
    assert isinstance(make_baseline("oracle_mc", make_loss("crps", num_quantiles=999)), OracleMCBaseline)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `TEST tests/test_oracle_mc_baseline.py`
Expected: FAIL with `ImportError: cannot import name 'OracleMCBaseline'`.

- [ ] **Step 3: Implement** `src/tabzz/priors/baselines/oracle_mc.py`:

```python
"""Cause-conditional oracle reference for the synthetic tilt (design 2026-09-27, §3)."""

import torch
from torch import Tensor

from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.interfaces.scoring import ScoringRule
from tabzz.losses.crps import crps_ensemble

from .base import Baseline


class OracleMCBaseline(Baseline):
    """ℓ_orc: fair ensemble CRPS of the generator's own re-draws of y, per dataset.

    Needs ``batch.y_oracle`` (``PriorConfig.oracle_samples > 0``). A dataset with any
    non-finite oracle draw or target on its test rows is invalid: its reference is 0 and
    ``last_valid`` is False, so RegretReward gives it g = 0.

    Args:
        scoring_rule: The training scoring rule (CRPS); kept for the propriety contract.
    """

    requires_proper_loss: bool = True

    def __init__(self, scoring_rule: ScoringRule) -> None:
        self.scoring_rule = scoring_rule
        self.last_valid: Tensor | None = None

    def __call__(self, batch: SyntheticBatch) -> Tensor:
        """Score the test rows of every dataset against its oracle ensemble.

        Args:
            batch: Batch whose ``y_oracle`` holds (B, T, M) oracle draws.

        Returns:
            (B,) reference CRPS; 0 for invalid datasets.

        Raises:
            ValueError: If the batch carries no oracle draws.
        """
        if batch.y_oracle is None:
            raise ValueError(
                "OracleMCBaseline needs oracle draws: use the synthetic prior with "
                "PriorConfig.oracle_samples > 0"
            )
        n = int(batch.train_sizes.min().item())
        y = batch.y[:, n:]
        ens = batch.y_oracle[:, n:].to(y.device)
        valid = (torch.isfinite(ens).all(dim=-1) & torch.isfinite(y)).all(dim=-1)
        score = crps_ensemble(torch.nan_to_num(ens), torch.nan_to_num(y)).mean(dim=-1)
        self.last_valid = valid
        return torch.where(valid, score, torch.zeros_like(score)).detach()
```

- [ ] **Step 4: Register it.**
  - In `factory.py`:
    - add `"oracle_mc"` to the tuple `("regret", "oracle", "regret_rmse", "regret_tabpfn")`;
    - add the branch below right after the `if name == "oracle":` branch;
    - add `'oracle_mc'` to the docstring's list and to the final error message.

    ```python
        if name == "oracle_mc":
            from .oracle_mc import OracleMCBaseline

            return OracleMCBaseline(loss_fn)
    ```

  - In `__init__.py`: add `from .oracle_mc import OracleMCBaseline`, and add
    `"OracleMCBaseline"` to `__all__` if the file defines one.

- [ ] **Step 5: Run the tests to verify they pass**

Run: `TEST tests/test_oracle_mc_baseline.py tests/test_baselines.py` (skip the second if
absent). Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add src/tabzz/priors/baselines/oracle_mc.py src/tabzz/priors/baselines/factory.py src/tabzz/priors/baselines/__init__.py tests/test_oracle_mc_baseline.py
git commit -m "feat(baselines): oracle_mc reference (fair ensemble CRPS of generator re-draws)"
```

---

### Task 5: Tilt diagnostics and the matched-batch check

**Files:**
- Modify: `src/tabzz/priors/rewards.py` (`RewardOut.ref`; `RegretReward` fills it)
- Modify: `src/tabzz/priors/tilted_prior.py` (`WeightedBatch.ref`)
- Modify: `src/tabzz/training/scheme/unified.py` (`step` metrics)
- Modify: `experiments/paper1/run_experiment.py` (log the new keys)
- Test: `tests/test_unified_scheme.py` (append)

**Interfaces:**
- Produces:
  - `RewardOut.ref: Tensor | None = None` and `WeightedBatch.ref: Tensor | None = None`,
    each `(B,)`.
  - When `ref` is present, step metrics include `ref_mean`, `ref_w`, `g_w` (floats).

- [ ] **Step 1: Write the failing tests** (append to `tests/test_unified_scheme.py`):

```python
class _SpreadBaseline:
    """Reference that varies across datasets, so g (and the tilt) is non-uniform."""

    def __call__(self, batch):
        n = int(batch.train_sizes.min())
        return -batch.y[:, n:].mean(dim=1)


class _RecordingPrior(RegressionMockPrior):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.ys = []

    def sample(self, batch_size, *, generator):
        b = super().sample(batch_size, generator=generator)
        self.ys.append(b.y.clone())
        return b


def test_uniform_and_tilt_arms_draw_identical_batches():
    """Same seed ⇒ same data in both arms; only the weights differ (design 2026-09-27)."""
    pu, pt = _RecordingPrior(batch_size=4), _RecordingPrior(batch_size=4)
    su = _scheme(adversary_cls=NoAdversary, prior=pu, reward_refresh_every=2)
    st = _scheme(prior=pt, baseline=_SpreadBaseline(), reward_refresh_every=2)
    gu, gt = torch.Generator().manual_seed(7), torch.Generator().manual_seed(7)
    for _ in range(4):
        su.step(gu)
        st.step(gt)
    assert len(pu.ys) == len(pt.ys) == 4
    assert all(torch.equal(a, b) for a, b in zip(pu.ys, pt.ys, strict=True))


def test_step_reports_weighted_and_unweighted_reference():
    m = _scheme(baseline=_SpreadBaseline()).step(torch.Generator().manual_seed(0))
    assert {"ref_mean", "ref_w", "g_w"} <= m.keys()
    assert m["ref_w"] != pytest.approx(m["ref_mean"])
```

- [ ] **Step 2: Run the tests**

Run: `TEST tests/test_unified_scheme.py`
- `test_step_reports_weighted_and_unweighted_reference`: Expected FAIL (KeyError / missing
  keys).
- `test_uniform_and_tilt_arms_draw_identical_batches`: Expected to **PASS already**. If it
  fails, stop and report: the spec's premise (no generator split needed) is wrong.

- [ ] **Step 3: Implement.**
  - In `rewards.py`:
    - add to `RewardOut` (after `valid`):

      ```python
          ref: Tensor | None = None
      ```

      and document `ref: (B,) reference score ℓ★ (RegretReward only), or None.` in its
      docstring;
    - in `RegretReward.__call__`, return `RewardOut(g=g.detach(), valid=valid, ref=ref.detach())`.
  - In `tilted_prior.py`:
    - add `ref: Tensor | None = None` as the last field of `WeightedBatch`, documented as
      `ref: (B,) reference score from the reward, or None.`;
    - pass `ref=out.ref` in the `WeightedBatch(...)` constructor call in `sample`.
  - In `unified.py` `step`, build the metrics dict in a variable and add the diagnostics before
    returning:

```python
        metrics = {
            "loss": float(loss.item()),
            "mean_excess": float(wb.excess[wb.valid].mean().item()) if wb.valid.any() else 0.0,
            "beta": wb.beta,
            "beta_saturated": wb.beta_saturated,
            "ess_frac": ess_fraction(wb.weights),
            "ess_frac_valid": _ess_frac_valid(wb.weights, wb.valid),
            "valid_frac": float(wb.valid.float().mean().item()),
            "anchor": anchor_val,
            "refreshed": refreshed,
            "lr": lr_used,
            **adv_metrics,
        }
        if wb.ref is not None and wb.valid.any():
            # Is the tilt choosing high-regret datasets, or merely noisy ones (high ℓ★)?
            v = wb.valid
            w = wb.weights[v] / wb.weights[v].sum()
            metrics["ref_mean"] = float(wb.ref[v].mean().item())
            metrics["ref_w"] = float((w * wb.ref[v]).sum().item())
            metrics["g_w"] = float((w * wb.excess[v]).sum().item())
        return metrics
```

  - In `run_experiment.py` `log_metrics`, extend the prefix tuple to
    `("kl_phi", "pi_", "family_beta", "ref_", "g_w")`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `TEST tests/test_unified_scheme.py tests/test_rewards.py tests/test_tilted_prior.py`
(skip absent files). Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/tabzz/priors/rewards.py src/tabzz/priors/tilted_prior.py src/tabzz/training/scheme/unified.py experiments/paper1/run_experiment.py tests/test_unified_scheme.py
git commit -m "feat(scheme): log weighted vs unweighted reference/regret; pin identical batches across arms"
```

---

### Task 6: Calibration columns in the eval

**Files:**
- Create: `src/tabzz/eval/calibration.py`
- Modify: `src/tabzz/eval/tabarena/runner.py` (`SplitRecord`, `evaluate_task`)
- Test: `tests/test_calibration.py` (create)

**Interfaces:**
- Produces:
  - `calibration_stats(q: Tensor, y: Tensor, tau: Tensor) -> dict`, with keys `cov50`,
    `cov80`, `cov95` (float) and `pit_hist` (str, 10 bin fractions joined by `;`).
  - New `SplitRecord` fields `cov50`, `cov80`, `cov95` (default nan) and `pit_hist`
    (default `""`).

- [ ] **Step 1: Write the failing tests**

```python
"""Interval coverage and PIT from predicted quantiles."""

import torch
from torch.distributions import Normal

from tabzz.eval.calibration import calibration_stats
from tabzz.eval.tabarena.runner import RunResult, SplitRecord, to_csv

_TAU = torch.linspace(0.0, 1.0, 1001)[1:-1]


def _q(scale: float, n: int) -> torch.Tensor:
    return (scale * Normal(0.0, 1.0).icdf(_TAU)).expand(n, -1)


def test_calibrated_quantiles_cover_at_nominal_rates():
    torch.manual_seed(0)
    s = calibration_stats(_q(1.0, 20000), torch.randn(20000), _TAU)
    assert abs(s["cov50"] - 0.50) < 0.02
    assert abs(s["cov80"] - 0.80) < 0.02
    assert abs(s["cov95"] - 0.95) < 0.01
    bins = [float(v) for v in s["pit_hist"].split(";")]
    assert len(bins) == 10 and all(abs(b - 0.1) < 0.015 for b in bins)


def test_overconfident_quantiles_undercover():
    torch.manual_seed(0)
    assert calibration_stats(_q(0.5, 5000), torch.randn(5000), _TAU)["cov95"] < 0.8


def test_split_record_csv_has_calibration_columns(tmp_path):
    rec = SplitRecord(
        task_id=1, repeat=0, fold=0, split_type="iid", n_train=10, n_val=0, n_test=5,
        metric="crps", crps=0.1, rmse=0.2, ref_score=0.1, regret=0.0, crossing_rate=0.0,
        cov50=0.5, cov80=0.8, cov95=0.95, pit_hist="0.1;0.1",
    )
    path = tmp_path / "r.csv"
    to_csv(RunResult(pool="all", mode="in_context", records=[rec]), str(path))
    header = path.read_text().splitlines()[0].split(",")
    assert {"cov50", "cov80", "cov95", "pit_hist"} <= set(header)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `TEST tests/test_calibration.py`
Expected: FAIL with `ModuleNotFoundError: No module named 'tabzz.eval.calibration'`.

- [ ] **Step 3: Implement** `src/tabzz/eval/calibration.py`:

```python
"""Calibration of predicted quantiles: central-interval coverage and the PIT histogram."""

import torch
from torch import Tensor


def calibration_stats(q: Tensor, y: Tensor, tau: Tensor, n_bins: int = 10) -> dict:
    """Coverage of the central 50/80/95% intervals and a PIT histogram.

    Args:
        q: (n, m) predicted quantiles at levels ``tau``, non-decreasing along m.
        y: (n,) targets.
        tau: (m,) quantile levels in (0, 1).
        n_bins: PIT histogram bins over [0, 1].

    Returns:
        Dict with ``cov50``, ``cov80``, ``cov95`` (fraction of targets inside the central
        interval) and ``pit_hist`` (bin fractions, ";"-joined). The PIT is the share of
        quantiles at or below the target.
    """
    tau = tau.to(q.device)
    out: dict = {}
    for c in (0.5, 0.8, 0.95):
        lo = int(torch.argmin((tau - (1 - c) / 2).abs()))
        hi = int(torch.argmin((tau - (1 + c) / 2).abs()))
        inside = (y >= q[:, lo]) & (y <= q[:, hi])
        out[f"cov{round(c * 100)}"] = float(inside.float().mean())
    pit = (q <= y.unsqueeze(-1)).float().mean(dim=-1)
    hist = torch.histc(pit, bins=n_bins, min=0.0, max=1.0) / max(1, pit.numel())
    out["pit_hist"] = ";".join(f"{v:.4f}" for v in hist.tolist())
    return out
```

- [ ] **Step 4: Wire it into the runner.** In `src/tabzz/eval/tabarena/runner.py`:
  - Add to `SplitRecord` after `seed`:

```python
    cov50: float = float("nan")  # central-interval coverage (calibration)
    cov80: float = float("nan")
    cov95: float = float("nan")
    pit_hist: str = ""  # PIT histogram, 10 bin fractions joined by ";"
```

  - Add `from tabzz.eval.calibration import calibration_stats` to the imports.
  - In `evaluate_task`, pass `**calibration_stats(q, y_test, tau)` to the `SplitRecord(...)`
    call, after `seed=seed`.

- [ ] **Step 5: Run the tests to verify they pass**

Run: `TEST tests/test_calibration.py tests/test_tabarena_runner.py tests/test_g2_sweep.py`
Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add src/tabzz/eval/calibration.py src/tabzz/eval/tabarena/runner.py tests/test_calibration.py
git commit -m "feat(eval): interval coverage and PIT histogram per split"
```

---

### Task 7: Configs, validation on a synthetic prior, probe and queue script

**Files:**
- Modify: `experiments/paper1/configs.py` (`_make_headline` kwarg; two presets)
- Modify: `experiments/paper1/run_experiment.py` (`_make_validator` no longer requires a real prior)
- Create: `experiments/paper1/oracle_probe.py`
- Create: `scripts/cloud/run_synth_tilt.sh`
- Test: `tests/test_build_scheme.py` (append)

**Interfaces:**
- Consumes: `PriorConfig.oracle_samples` (Task 3), `"oracle_mc"` (Task 4).
- Produces: configs `s_synth_uniform_full` and `s_synth_oracle_tilt_full`.

- [ ] **Step 1: Write the failing test** (append to `tests/test_build_scheme.py`):

```python
def test_synthetic_arms_differ_only_in_reward_and_adversary():
    """Synthetic oracle-tilt ablation (design 2026-09-27): identical data and recipe."""
    import dataclasses

    from experiments.paper1.configs import CONFIGS

    on, off = CONFIGS["s_synth_oracle_tilt_full"], CONFIGS["s_synth_uniform_full"]
    assert (on.reward, on.scheme_cfg.adversary) == ("oracle_mc", "reweight")
    assert (off.reward, off.scheme_cfg.adversary) == ("oracle", "none")
    assert on.prior == off.prior == "tabicl"
    assert on.prior_cfg == off.prior_cfg and on.prior_cfg.oracle_samples == 64
    assert on.model_cfg == off.model_cfg and on.model_cfg.trainable == "full"
    assert on.training_cfg == off.training_cfg
    assert (on.scheme_cfg.anchor, on.scheme_cfg.gamma) == ("l2sp", 0.003)
    diff = {
        f.name for f in dataclasses.fields(on.scheme_cfg)
        if getattr(on.scheme_cfg, f.name) != getattr(off.scheme_cfg, f.name)
    }
    assert diff == {"adversary"}
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `TEST tests/test_build_scheme.py::test_synthetic_arms_differ_only_in_reward_and_adversary`
Expected: FAIL with `KeyError: 's_synth_oracle_tilt_full'`.

- [ ] **Step 3: Add the kwarg and the presets.** In `experiments/paper1/configs.py`:
  - Add `oracle_samples: int = 0,` to `_make_headline`'s signature, after `ess_target_frac`.
  - Document it in the docstring:
    `oracle_samples: Oracle re-draws per target on the synthetic prior (0 = off).`
  - Set it next to `prior_cfg.fast_draw = fast_draw`: `prior_cfg.oracle_samples = oracle_samples`.
  - Append to `_FULL_SPECS`, before the Real-TabPFN-style `g2_corpus_full` entry:

```python
    # Synthetic post-training (docs/design/2026-09-27-synthetic-oracle-tilt-design.md): the
    # released model on its own synthetic prior, full FT + L2-SP, val on OpenML held-out.
    # Both arms carry 64 oracle draws per target so their data is identical; only the tilt
    # arm scores them (regret vs the cause-conditional oracle). lr is set by the probe.
    *[
        dict(name=name, prior="tabicl", reward=reward, loss="crps", update="round",
             anchor=0.003, seeds=[0, 1, 2], lora_rank=0, trainable="full", lr=1e-6,
             adversary=adversary, anchor_kind="l2sp", max_steps=4000,
             lr_schedule="cosine", warmup_steps=100, max_seq_len=512, batch_size=16,
             val_every=100, val_seq_len=1024, patience=8, fast_draw=True, oracle_samples=64)
        for name, reward, adversary in (
            ("s_synth_uniform_full", "oracle", "none"),
            ("s_synth_oracle_tilt_full", "oracle_mc", "reweight"),
        )
    ],
```

  `fast_draw=True` only affects the real-data validation prior. It keeps the validation
  batches identical to every earlier run (val@0 = 0.12132).

- [ ] **Step 4: Let validation run with a synthetic training prior.** In `_make_validator`
  (`experiments/paper1/run_experiment.py`):
  - delete the `if cfg.prior not in _REAL_PRIORS: raise ValueError(...)` lines;
  - delete the `Raises:` section of the docstring;
  - change `cfg: ExperimentConfig (``prior`` must be "real").` to `cfg: ExperimentConfig.`

  Validation always reads the OpenML held-out tasks, whatever the training prior. There is no
  cheap test, because it loads OpenML data; the box timing probe in Step 8 exercises it.

- [ ] **Step 5: Run the test to verify it passes**

Run: `TEST tests/test_build_scheme.py tests/test_run_experiment_checkpoint.py`
Expected: all pass.

- [ ] **Step 6: Write the probe** `experiments/paper1/oracle_probe.py` (a one-off box script,
  not a test):

```python
"""Box probe for the synthetic oracle tilt: generation cost and regret size (not a test).

For each dataset length, draws a few batches from the synthetic prior with oracle draws,
scores the released model on the cross-fit score half, and prints: seconds per batch, mean
model CRPS, mean oracle CRPS, mean clamped regret g, share of datasets with g > 0, and the
Monte Carlo noise of the oracle CRPS (from two half-ensembles). The tilt only makes sense if
mean g is well above that noise (design 2026-09-27, §7).

Usage:
    python -m experiments.paper1.oracle_probe --lens 512,1024 --oracle 64 --batches 4 --device cuda
"""

import argparse
import dataclasses
import time

import torch


def main() -> None:
    """Parse arguments and print one summary line per dataset length."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--lens", default="512,1024")
    p.add_argument("--oracle", type=int, default=64)
    p.add_argument("--batches", type=int, default=4)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    from experiments.paper1.configs import CONFIGS
    from tabzz.adapters.tabicl_model import TabICLModel
    from tabzz.adapters.tabicl_prior import TabICLPrior
    from tabzz.losses.crps import crps_ensemble
    from tabzz.losses.registry import make_loss
    from tabzz.priors.baselines import make_baseline
    from tabzz.utils.batch_rows import split_query_rows

    cfg = CONFIGS["s_synth_oracle_tilt_full"]
    model = TabICLModel(cfg.model_cfg, device=args.device)
    model.eval()
    loss_fn = make_loss("crps", num_quantiles=cfg.model_cfg.num_quantiles)
    ref = make_baseline("oracle_mc", loss_fn)
    for seq_len in (int(s) for s in args.lens.split(",")):
        pc = dataclasses.replace(cfg.prior_cfg, max_seq_len=seq_len, oracle_samples=args.oracle)
        prior = TabICLPrior(pc, device=args.device)
        g = torch.Generator().manual_seed(0)
        stats = {k: [] for k in ("sec", "ell", "orc", "g", "pos", "mc", "valid")}
        for _ in range(args.batches):
            t0 = time.perf_counter()
            batch = prior.sample(pc.batch_size, generator=g)
            stats["sec"].append(time.perf_counter() - t0)
            score, _ = split_query_rows(batch, g)
            with torch.no_grad():
                ell = loss_fn(model.forward_train(score), score).float()
            orc = ref(score).to(ell.device)
            v = ref.last_valid.to(ell.device)
            n = int(score.train_sizes.min())
            ens, y = score.y_oracle[:, n:].nan_to_num(), score.y[:, n:]
            h = ens.shape[-1] // 2
            half_gap = (crps_ensemble(ens[..., :h], y) - crps_ensemble(ens[..., h:], y)).mean(-1)
            gap = ell - orc
            stats["ell"].append(float(ell[v].mean()))
            stats["orc"].append(float(orc[v].mean()))
            stats["g"].append(float(gap.clamp(min=0)[v].mean()))
            stats["pos"].append(float((gap > 0)[v].float().mean()))
            stats["mc"].append(float(half_gap.abs()[v].mean()) / 2)
            stats["valid"].append(float(v.float().mean()))
        mean = {k: sum(x) / len(x) for k, x in stats.items()}
        print(
            f"len={seq_len}  M={args.oracle}  gen={mean['sec']:.1f}s/batch  "
            f"model={mean['ell']:.4f}  oracle={mean['orc']:.4f}  g={mean['g']:.4f}  "
            f"g>0={mean['pos']:.0%}  mc_noise~{mean['mc']:.4f}  valid={mean['valid']:.0%}",
            flush=True,
        )


if __name__ == "__main__":
    main()
```

- [ ] **Step 7: Write the box queue** `scripts/cloud/run_synth_tilt.sh`:

```bash
#!/usr/bin/env bash
# Synthetic oracle-tilt runs (docs/design/2026-09-27-synthetic-oracle-tilt-design.md, §5).
# Run from the repo root (/home/tabzz), detached:
#   setsid nohup bash scripts/cloud/run_synth_tilt.sh probe      > /home/synth_probe.log 2>&1 &
#   setsid nohup bash scripts/cloud/run_synth_tilt.sh lr         > /home/synth_lr.log 2>&1 &
#   setsid nohup bash scripts/cloud/run_synth_tilt.sh main 1e-6  > /home/synth_main.log 2>&1 &
# Every stage is resumable: rerun the same command after a pause.
set -euo pipefail
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export PYTORCH_ALLOC_CONF=expandable_segments:True
stage="${1:?stage: probe | lr | main <lr>}"
reuse_g1() { mkdir -p "$1"; cp -n runs/corpus_tilt/g1.pt runs/corpus_tilt/g1.csv "$1"/ 2>/dev/null || true; }
sweep() { python -m experiments.paper1.g2_sweep --gammas 0.003 --ckpt-every 200 \
  --train-corpus experiments/corpus/train_corpus.csv "$@"; }
case "$stage" in
  probe)
    python -m experiments.paper1.oracle_probe --lens 512,1024 --oracle 64 --batches 4
    reuse_g1 runs/synth_timing
    python -m experiments.paper1.g2_sweep --root runs/synth_timing \
      --timing s_synth_uniform_full,s_synth_oracle_tilt_full ;;
  lr)
    reuse_g1 runs/synth_uniform_lr
    sweep --config s_synth_uniform_full --lrs 1e-6,3e-6 --seeds 0 --root runs/synth_uniform_lr ;;
  main)
    lr="${2:?main needs the lr chosen on val}"
    for arm in uniform oracle_tilt; do
      reuse_g1 "runs/synth_$arm"
      sweep --config "s_synth_${arm}_full" --lrs "$lr" --seeds 0,1,2 --root "runs/synth_$arm"
    done ;;
  *) echo "unknown stage $stage" >&2; exit 2 ;;
esac
```

  Syntax-check it: `bash -n scripts/cloud/run_synth_tilt.sh` (no output means OK).

- [ ] **Step 8: Smoke-run the probe on CPU** (seconds; not a test). Use the tiny length:

Run (PowerShell, worktree PYTHONPATH): `conda run -n tabzz python -m experiments.paper1.oracle_probe --lens 48 --oracle 8 --batches 1 --device cpu`
Expected: one `len=48 ...` line with finite numbers. If the released weights are not cached
locally, it fails on the download. That is acceptable: record it and move on, since the box
has them cached.

- [ ] **Step 9: Lint and commit**

```bash
conda run -n tabzz ruff check experiments/paper1 tests/test_build_scheme.py
git add experiments/paper1/configs.py experiments/paper1/run_experiment.py experiments/paper1/oracle_probe.py scripts/cloud/run_synth_tilt.sh tests/test_build_scheme.py
git commit -m "feat(paper1): synthetic uniform / oracle-tilt arms, probe, and box queue"
```

---

### Task 8: Full-suite check and docs index

**Files:**
- Modify: `docs/reports/2026-09-27-post-training-report.md` (one status line)

- [ ] **Step 1: Run the whole fast suite and lint**

Run: `TEST tests/` and `conda run -n tabzz ruff check src tests experiments`
Expected: all pass (447 before this plan, plus the new tests), ruff clean.

- [ ] **Step 2: Record completion.** Add one line under "Next" in
  `docs/reports/2026-09-27-post-training-report.md`: "Code for (1) is in (plan
  2026-09-27-synthetic-oracle-tilt-plan); box stages: probe → lr → main."

- [ ] **Step 3: Commit**

```bash
git add docs/reports/2026-09-27-post-training-report.md
git commit -m "docs: synthetic oracle-tilt code complete"
```
