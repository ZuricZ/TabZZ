# Decoupled ICL — Plan 1: Privileged-Label Generation (MLP-SCM) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the synthetic generator emit, per dataset, a `f_signal` channel — the noiseless signal `f_τ` per row, standardized into the same space as `y` — so the realized noise `ε* = y − f_signal` is available downstream for the decoupled signal/noise loss and signal regret.

**Architecture:** A new adapter `privileged_labels.py` replicates `MLPSCM`'s forward with **fixed causes + fixed output-indices**, Monte-Carlo-averaging the y-node over `M` fresh noise draws to get `f_τ` (raw space). `generate_scm_dataset(privileged=True)` runs this path, applies `Reg2Cls`'s per-dataset y-standardization to `f_τ` so it matches `y`, and returns a 4-tuple `(X, y, d, f_signal)`. `SyntheticBatch` gains an optional `f_signal` channel; `LearnableHPPrior` carries it when `PriorConfig.privileged` is set. **MLP-SCM only** — Tree-SCM privileged extraction is deferred (forced to MLP-SCM in privileged mode).

**Tech Stack:** PyTorch 2.10, Python 3.13, pytest, conda env `tabzz`. Vendored TabICL (`MLPSCM`, `Reg2Cls`, `GaussianNoise`) reached only through `src/tabzz/adapters/` (Adapter seam).

**Spec:** `docs/superpowers/specs/2026-06-20-decoupled-icl-design.md` (§4 privileged-label extractor / label-carrying batch / label emission; §3 noise-MC M=32; §3 causal-mode accept-bias).

---

## File Structure

- **Create** `src/tabzz/adapters/privileged_labels.py` — `mlp_signal_labels(scm, M)` extractor + `standardize_like_y(f_raw, y_raw)` helper. Only responsibility: turn an `MLPSCM` instance into `(X_raw, y_raw, f_raw)` with fixed causes/indices, and map `f_raw` into `y`'s standardized space.
- **Modify** `src/tabzz/interfaces/dataset.py` — add optional `f_signal: Tensor | None = None` to `SyntheticBatch`.
- **Modify** `src/tabzz/config/base.py` — add `PriorConfig.privileged: bool = False` and `PriorConfig.privileged_mc_samples: int = 32`.
- **Modify** `src/tabzz/adapters/scm_factory.py` — `generate_scm_dataset(..., privileged=False, mc_samples=32)`; when `privileged`, force MLP-SCM, use the extractor, return 4-tuple `(X, y, d, f_signal)`.
- **Modify** `src/tabzz/priors/learnable_hp_prior.py` — when `cfg.privileged`, call the 4-tuple path and attach `f_signal` to the batch.
- **Create** `tests/test_privileged_labels.py` — extractor unit tests.
- **Modify** `tests/test_scm_factory.py` — `generate_scm_dataset(privileged=True)` returns a valid 4-tuple. (If the file does not exist, create it.)
- **Modify** `tests/test_learnable_hp_prior.py` — privileged batch carries `f_signal` of shape `(B, T)`. (If the file does not exist, create it.)

**Invariants honored:** only `adapters/` imports tabicl internals; `train_sizes.min()` split unaffected (this plan touches generation, not loss); no `third_party/` edits (the extractor *reads* `scm.layers` / `scm.xsampler` and replicates the public forward logic — it never edits vendored source).

---

## Background the executor needs

`MLPSCM.forward()` (`third_party/tabicl/src/tabicl/prior/_mlp_scm.py:245`) does:

```python
causes = self.xsampler.sample()          # (T, num_causes) — fresh RNG draw
outputs = [causes]
for layer in self.layers:                # layers[0] = Linear; layers[1:] = Sequential(act, Linear, GaussianNoise)
    outputs.append(layer(outputs[-1]))
outputs = outputs[2:]                     # drop causes and first-linear output
X, y = self.handle_outputs(causes, outputs)
```

`handle_outputs` (`:268`):
- **causal** (`is_causal=True`): `outputs_flat = cat(outputs, -1)`; `random_perm = randperm(W-1)` (or an `in_clique` block); `indices_X = random_perm[num_outputs : num_outputs+num_features]`; `indices_y = range(-num_outputs,0)` when `y_is_effect` else `random_perm[:num_outputs]`; sort `indices_X` if `sort_features`. `X = flat[:, indices_X]`, `y = flat[:, indices_y]`.
- **non-causal** (`is_causal=False`): `X = causes`, `y = outputs[-1]`.

`GaussianNoise.forward(X)` (`_utils.py:15`) = `X + torch.normal(0, std)`. The **only** stochastic node in the layer stack is this noise; everything else (Linear, Tanh) is deterministic given `causes`. So fixing `causes` and the output-index selection, then re-running the stack `M` times, varies **only** the injected noise → the per-row mean of the y-node is `f_τ = E_ε[G(causes, ε)]` exactly.

`Reg2Cls.forward` for regression (`num_classes=0`, `_reg2cls.py:322`) standardizes `y` by `(y − nanmean(y)) / clip(nanstd(y, ddof=1), 1e-6)` then clips to `±100`. `f_τ` must get the **same** affine (computed from `y_raw`) to live in the model's target space.

---

## Task 1: Add `f_signal` to `SyntheticBatch`

**Files:**
- Modify: `src/tabzz/interfaces/dataset.py`
- Test: `tests/test_dataset.py` (create if absent)

- [ ] **Step 1: Write the failing test**

Create/append `tests/test_dataset.py`:

```python
import torch

from tabzz.interfaces.dataset import SyntheticBatch


def test_synthetic_batch_f_signal_defaults_none():
    b = SyntheticBatch(
        X=torch.zeros(2, 5, 3),
        y=torch.zeros(2, 5),
        d=torch.tensor([3, 3]),
        seq_lens=torch.tensor([5, 5]),
        train_sizes=torch.tensor([3, 3]),
    )
    assert b.f_signal is None


def test_synthetic_batch_f_signal_set():
    f = torch.randn(2, 5)
    b = SyntheticBatch(
        X=torch.zeros(2, 5, 3),
        y=torch.zeros(2, 5),
        d=torch.tensor([3, 3]),
        seq_lens=torch.tensor([5, 5]),
        train_sizes=torch.tensor([3, 3]),
        f_signal=f,
    )
    assert torch.equal(b.f_signal, f)
    assert b.f_signal.shape == (2, 5)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `conda run -n tabzz python -m pytest tests/test_dataset.py -v`
Expected: FAIL — `TypeError: __init__() got an unexpected keyword argument 'f_signal'`.

- [ ] **Step 3: Add the field**

In `src/tabzz/interfaces/dataset.py`, add the field after `task` (it must come last because it has a default and `task` already has one):

```python
    train_sizes: Tensor  # (B,)
    task: str = "classification"
    f_signal: Tensor | None = None  # (B, T) noiseless signal f_τ aligned with y; None unless privileged
```

- [ ] **Step 4: Run test to verify it passes**

Run: `conda run -n tabzz python -m pytest tests/test_dataset.py -v`
Expected: PASS (both tests).

- [ ] **Step 5: Commit**

```bash
git add src/tabzz/interfaces/dataset.py tests/test_dataset.py
git commit -m "feat(dataset): add optional f_signal channel to SyntheticBatch"
```

---

## Task 2: Config flags for privileged generation

**Files:**
- Modify: `src/tabzz/config/base.py:48-61` (the `PriorConfig` dataclass)
- Test: `tests/test_config.py` (create if absent)

- [ ] **Step 1: Write the failing test**

Create/append `tests/test_config.py`:

```python
from tabzz.config.base import PriorConfig


def test_prior_config_privileged_defaults():
    cfg = PriorConfig()
    assert cfg.privileged is False
    assert cfg.privileged_mc_samples == 32


def test_prior_config_privileged_override():
    cfg = PriorConfig(privileged=True, privileged_mc_samples=8)
    assert cfg.privileged is True
    assert cfg.privileged_mc_samples == 8
```

- [ ] **Step 2: Run test to verify it fails**

Run: `conda run -n tabzz python -m pytest tests/test_config.py -v`
Expected: FAIL — `AttributeError: 'PriorConfig' object has no attribute 'privileged'`.

- [ ] **Step 3: Add the fields**

In `src/tabzz/config/base.py`, inside `PriorConfig`, add after `max_train_size`:

```python
    max_train_size: float = 0.9
    privileged: bool = False  # emit f_signal labels (decoupled ICL); MLP-SCM only
    privileged_mc_samples: int = 32  # M: noise-MC draws for f_τ mean (decoupled ICL)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `conda run -n tabzz python -m pytest tests/test_config.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/tabzz/config/base.py tests/test_config.py
git commit -m "feat(config): add PriorConfig.privileged + privileged_mc_samples"
```

---

## Task 3: The MLP-SCM privileged-label extractor

**Files:**
- Create: `src/tabzz/adapters/privileged_labels.py`
- Test: `tests/test_privileged_labels.py`

This is the core task. The extractor replicates `MLPSCM.handle_outputs`' index logic **once**, then MC-averages the y-node.

- [ ] **Step 1: Write the failing test (shapes + non-causal causes identity)**

Create `tests/test_privileged_labels.py`:

```python
import torch
from tabicl.prior._mlp_scm import MLPSCM

from tabzz.adapters.privileged_labels import mlp_signal_labels, standardize_like_y


def _tiny_scm(is_causal: bool, noise_std: float = 0.3, seed: int = 0) -> MLPSCM:
    torch.manual_seed(seed)
    return MLPSCM(
        seq_len=64,
        num_features=4,
        is_causal=is_causal,
        num_causes=4,
        num_layers=3,
        hidden_dim=16,
        noise_std=noise_std,
        device="cpu",
    )


def test_extractor_shapes_and_dtype():
    scm = _tiny_scm(is_causal=True)
    X_raw, y_raw, f_raw = mlp_signal_labels(scm, M=16)
    assert X_raw.shape == (64, 4)
    assert y_raw.shape == (64,)
    assert f_raw.shape == (64,)
    assert torch.isfinite(f_raw).all()
    assert f_raw.dtype == torch.float32


def test_noncausal_X_equals_causes():
    # In non-causal mode the extractor must use the sampled causes directly as X.
    scm = _tiny_scm(is_causal=False)
    X_raw, y_raw, f_raw = mlp_signal_labels(scm, M=8)
    # X is the causes -> exactly num_features columns, finite, not all-zero.
    assert X_raw.shape == (64, 4)
    assert torch.isfinite(X_raw).all()
    assert X_raw.abs().sum() > 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `conda run -n tabzz python -m pytest tests/test_privileged_labels.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'tabzz.adapters.privileged_labels'`.

- [ ] **Step 3: Implement the extractor**

Create `src/tabzz/adapters/privileged_labels.py`:

```python
import random

import torch
from torch import Tensor

# vendored TabICL types reached only here (Adapter seam).
from tabicl.prior._mlp_scm import MLPSCM
from tabicl.prior._reg2cls import torch_nanstd


def _run_layers(scm: MLPSCM, causes: Tensor) -> list[Tensor]:
    """Run MLPSCM's layer stack on fixed causes, returning forward()'s `outputs[2:]`.

    Mirrors MLPSCM.forward: the first two entries (causes and the first bare
    Linear output) are dropped. GaussianNoise inside each layer draws fresh noise
    on every call, so repeated calls with the same `causes` vary only the noise.

    Args:
        scm: The MLPSCM instance (its `.layers` are read, never mutated).
        causes: Fixed causes tensor of shape (seq_len, num_causes).

    Returns:
        List of per-layer output tensors, matching `forward()`'s `outputs[2:]`.
    """
    outs = [causes]
    h = causes
    for layer in scm.layers:
        h = layer(h)
        outs.append(h)
    return outs[2:]


def mlp_signal_labels(scm: MLPSCM, M: int) -> tuple[Tensor, Tensor, Tensor]:
    """Extract (X_raw, y_raw, f_raw) from one MLPSCM with fixed causes/indices.

    Replicates MLPSCM.handle_outputs' index selection ONCE, takes the actual
    dataset from the first noise draw, and Monte-Carlo-averages the y-node over
    `M` fresh noise draws (at the fixed causes and indices) to estimate
    f_τ = E_ε[G(causes, ε)] per row. Everything is RAW (pre-Reg2Cls) space.

    Args:
        scm: An un-run MLPSCM (built but `forward()` not yet called).
        M: Number of noise-MC draws for the f_τ mean (>= 1).

    Returns:
        X_raw: (seq_len, num_features) features of the actual (first) draw.
        y_raw: (seq_len,) target of the actual draw (one noise realization).
        f_raw: (seq_len,) MC-mean noiseless signal at the fixed causes.
    """
    causes = scm.xsampler.sample()  # (T, num_causes) — fixed for all M draws

    if scm.is_causal:
        outs0 = _run_layers(scm, causes)
        flat0 = torch.cat(outs0, dim=-1)
        width = flat0.shape[-1]
        # Index selection — mirrors MLPSCM.handle_outputs, computed ONCE.
        if scm.in_clique:
            start = random.randint(0, width - scm.num_outputs - scm.num_features)
            random_perm = start + torch.randperm(
                scm.num_outputs + scm.num_features, device=causes.device
            )
        else:
            random_perm = torch.randperm(width - 1, device=causes.device)
        indices_X = random_perm[scm.num_outputs : scm.num_outputs + scm.num_features]
        if scm.y_is_effect:
            indices_y = list(range(-scm.num_outputs, 0))
        else:
            indices_y = random_perm[: scm.num_outputs]
        if scm.sort_features:
            indices_X, _ = torch.sort(indices_X)

        X_raw = flat0[:, indices_X]
        y_samples = [flat0[:, indices_y]]
        for _ in range(max(0, M - 1)):
            flat = torch.cat(_run_layers(scm, causes), dim=-1)
            y_samples.append(flat[:, indices_y])
    else:
        # Non-causal: X = causes, y = final output layer.
        outs0 = _run_layers(scm, causes)
        X_raw = causes
        y_samples = [outs0[-1]]
        for _ in range(max(0, M - 1)):
            y_samples.append(_run_layers(scm, causes)[-1])

    y_raw = y_samples[0]
    f_raw = torch.stack(y_samples, dim=0).mean(dim=0)
    if scm.num_outputs == 1:
        y_raw = y_raw.squeeze(-1)
        f_raw = f_raw.squeeze(-1)

    # Mirror MLPSCM.forward's NaN guard so degenerate draws stay finite.
    bad = ~torch.isfinite(y_raw) | ~torch.isfinite(f_raw)
    if bad.any():
        X_raw = torch.nan_to_num(X_raw, nan=0.0, posinf=0.0, neginf=0.0)
        y_raw = torch.where(bad, torch.full_like(y_raw, -100.0), y_raw)
        f_raw = torch.where(bad, torch.full_like(f_raw, -100.0), f_raw)

    return X_raw.float(), y_raw.float(), f_raw.float()


def standardize_like_y(f_raw: Tensor, y_raw: Tensor, clip_value: float = 100.0) -> Tensor:
    """Apply Reg2Cls' per-dataset y-standardization affine to f_raw.

    Reg2Cls standardizes y by (y - nanmean(y)) / clip(nanstd(y, ddof=1), 1e-6),
    clipped to ±clip_value. f_τ must get the SAME affine (from y_raw's stats) so
    it lives in the model's standardized target space.

    Args:
        f_raw: (T,) raw-space signal labels.
        y_raw: (T,) raw-space targets (defines the affine).
        clip_value: Symmetric clip bound, matching Reg2Cls.standard_scaling.

    Returns:
        (T,) standardized signal labels f_signal aligned with the standardized y.
    """
    mean = torch.nanmean(y_raw)
    ddof = 1 if y_raw.shape[0] > 1 else 0
    std = torch_nanstd(y_raw.unsqueeze(-1), dim=0, ddof=ddof).squeeze(-1).clip(min=1e-6)
    return torch.clip((f_raw - mean) / std, min=-clip_value, max=clip_value)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `conda run -n tabzz python -m pytest tests/test_privileged_labels.py -v`
Expected: PASS (both tests).

- [ ] **Step 5: Commit**

```bash
git add src/tabzz/adapters/privileged_labels.py tests/test_privileged_labels.py
git commit -m "feat(adapters): MLP-SCM privileged-label extractor (fixed-cause noise-MC)"
```

---

## Task 4: Extractor correctness — zero-noise and MC-stability

**Files:**
- Modify: `tests/test_privileged_labels.py`

These tests pin the two correctness anchors: with noise off, `f_τ == y`; with noise on, the MC mean's seed-to-seed wobble shrinks as `M` grows.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_privileged_labels.py`:

```python
def _zero_all_noise(scm):
    from tabicl.prior._utils import GaussianNoise
    for m in scm.modules():
        if isinstance(m, GaussianNoise):
            m.std = 0.0


def test_zero_noise_signal_equals_target():
    # With every GaussianNoise std set to 0, all MC draws are identical and the
    # noiseless signal must equal the realized target exactly.
    scm = _tiny_scm(is_causal=True, noise_std=0.3, seed=1)
    _zero_all_noise(scm)
    _, y_raw, f_raw = mlp_signal_labels(scm, M=8)
    assert torch.allclose(y_raw, f_raw, atol=1e-6)


def test_mc_mean_stabilizes_with_more_samples():
    # The MC estimate of f_τ should vary less between two noise realizations when
    # M is large than when M is small (variance of a mean ~ 1/M). Fix causes by
    # reseeding the sampler identically across the two runs at each M.
    def f_for(M: int, seed: int):
        scm = _tiny_scm(is_causal=False, noise_std=1.0, seed=5)
        torch.manual_seed(seed)  # only the noise stream differs across seeds
        _, _, f_raw = mlp_signal_labels(scm, M=M)
        return f_raw

    # Same causes (scm built with seed=5), different noise (manual_seed differs).
    small = (f_for(4, 100) - f_for(4, 200)).abs().mean().item()
    large = (f_for(256, 100) - f_for(256, 200)).abs().mean().item()
    assert large < small


def test_standardize_like_y_matches_reg2cls_scale():
    y_raw = torch.randn(200) * 3.0 + 5.0
    f_raw = y_raw.clone()
    f_std = standardize_like_y(f_raw, y_raw)
    # f_raw == y_raw => standardized f has ~zero mean and ~unit std.
    assert abs(f_std.mean().item()) < 0.05
    assert abs(f_std.std(unbiased=True).item() - 1.0) < 0.05
    assert f_std.abs().max().item() <= 100.0
```

- [ ] **Step 2: Run tests to verify they fail or pass**

Run: `conda run -n tabzz python -m pytest tests/test_privileged_labels.py -v`
Expected: `test_zero_noise_signal_equals_target` and `test_standardize_like_y_matches_reg2cls_scale` should PASS immediately (implementation already supports them). `test_mc_mean_stabilizes_with_more_samples` should PASS; if it is flaky, that signals a real isolation bug (causes not actually fixed) — investigate before proceeding.

- [ ] **Step 3: No new implementation needed**

These tests validate Task 3's implementation. If `test_mc_mean_stabilizes_with_more_samples` fails, the cause is that `manual_seed` is also reseeding the causes path; fix by building the SCM with the causes already materialized — confirm `scm.xsampler.sample()` is the only causes draw and that it is called before the per-M loop (it is, in `mlp_signal_labels`).

- [ ] **Step 4: Run the full extractor test module**

Run: `conda run -n tabzz python -m pytest tests/test_privileged_labels.py -v`
Expected: PASS (all five tests).

- [ ] **Step 5: Commit**

```bash
git add tests/test_privileged_labels.py
git commit -m "test(adapters): zero-noise and MC-stability anchors for signal extractor"
```

---

## Task 5: Wire privileged emission into `generate_scm_dataset`

**Files:**
- Modify: `src/tabzz/adapters/scm_factory.py:99-185`
- Test: `tests/test_scm_factory.py` (create if absent)

- [ ] **Step 1: Write the failing test**

Create/append `tests/test_scm_factory.py`:

```python
import torch

from tabzz.adapters.scm_factory import generate_scm_dataset


def test_privileged_returns_four_tuple_aligned():
    out = generate_scm_dataset(
        hp_dict={},
        seq_len=64,
        num_features=4,
        train_size=32,
        max_features=8,
        max_classes=10,
        device="cpu",
        task="regression",
        privileged=True,
        mc_samples=8,
    )
    assert len(out) == 4
    X, y, d, f_signal = out
    assert X.shape == (64, 8)            # padded to max_features
    assert y.shape == (64,)
    assert f_signal.shape == (64,)       # aligned with y
    assert torch.isfinite(f_signal).all()
    assert y.dtype == torch.float32 and f_signal.dtype == torch.float32


def test_non_privileged_still_three_tuple():
    out = generate_scm_dataset(
        hp_dict={}, seq_len=32, num_features=4, train_size=16,
        max_features=8, max_classes=10, device="cpu", task="regression",
    )
    assert len(out) == 3
```

- [ ] **Step 2: Run test to verify it fails**

Run: `conda run -n tabzz python -m pytest tests/test_scm_factory.py -v`
Expected: FAIL — `generate_scm_dataset() got an unexpected keyword argument 'privileged'`.

- [ ] **Step 3: Implement the privileged branch**

In `src/tabzz/adapters/scm_factory.py`, update the imports at the top:

```python
from tabzz.adapters.privileged_labels import mlp_signal_labels, standardize_like_y
```

Change the `generate_scm_dataset` signature (add two params after `mix_probas`):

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
    allow_tree: bool = True,
    reparam: bool = False,
    mix_probas: tuple[float, float] = (0.7, 0.3),
    privileged: bool = False,
    mc_samples: int = 32,
):
```

Add to the docstring's Returns section:

```python
        When privileged=True, returns a 4-tuple (X, y, d, f_signal) where
        f_signal: (seq_len,) is the standardized noiseless signal aligned with y.
        Privileged mode forces MLP-SCM (Tree-SCM extraction is not implemented).
```

Insert the privileged path **before** the existing `for _ in range(10):` retry loop (i.e., right after the `params = {...}` block ends at line ~153):

```python
    if privileged:
        if task != "regression":
            raise ValueError("privileged=True requires task='regression'")
        for _ in range(10):
            with torch.no_grad(), joblib.parallel_config(backend="threading"):
                scm = _build_scm("mlp_scm", hp_dict, seq_len, num_features, device)
                X_raw, y_raw, f_raw = mlp_signal_labels(scm, M=mc_samples)
            # Standardize f with y's affine BEFORE Reg2Cls mutates y.
            f_std = standardize_like_y(f_raw, y_raw)
            X_out, y_out = Reg2Cls(params)(X_raw, y_raw)  # y_out standardized identically

            X_b = X_out.unsqueeze(0)
            y_b = y_out.unsqueeze(0)
            d_b = torch.tensor([num_features], device=device, dtype=torch.long)
            X_b, d_b = Prior.delete_unique_features(X_b, d_b)
            if (d_b > 0).all():
                return (
                    X_b.squeeze(0).float(),
                    y_b.squeeze(0).float(),
                    d_b.squeeze(0),
                    f_std.float(),
                )
        # Fallback: degenerate zero dataset with zero signal.
        return (
            torch.zeros(seq_len, max_features, device=device),
            torch.zeros(seq_len, dtype=torch.float32, device=device),
            torch.tensor(1, dtype=torch.long, device=device),
            torch.zeros(seq_len, dtype=torch.float32, device=device),
        )
```

Note: `mlp_signal_labels` produces `y_raw`/`f_raw` from the **same** mechanism, and `Reg2Cls` standardizes `y_raw` with `nanmean/nanstd` exactly as `standardize_like_y` does for `f_raw`, so `y_out` and `f_std` share one affine and stay aligned.

- [ ] **Step 4: Run test to verify it passes**

Run: `conda run -n tabzz python -m pytest tests/test_scm_factory.py -v`
Expected: PASS (both tests).

- [ ] **Step 5: Commit**

```bash
git add src/tabzz/adapters/scm_factory.py tests/test_scm_factory.py
git commit -m "feat(scm_factory): privileged=True emits standardized f_signal (MLP-SCM)"
```

---

## Task 6: Carry `f_signal` through `LearnableHPPrior`

**Files:**
- Modify: `src/tabzz/priors/learnable_hp_prior.py:241-289`
- Test: `tests/test_learnable_hp_prior.py` (create if absent)

- [ ] **Step 1: Write the failing test**

Create/append `tests/test_learnable_hp_prior.py`:

```python
import torch

from tabzz.config.base import LearnableHPConfig, PriorConfig
from tabzz.priors.learnable_hp_prior import LearnableHPPrior


def test_privileged_batch_carries_f_signal():
    prior = LearnableHPPrior(
        cfg=LearnableHPConfig(),
        prior_cfg=PriorConfig(
            task="regression", batch_size=2, max_seq_len=64,
            min_features=4, max_features=6, privileged=True, privileged_mc_samples=8,
        ),
        device="cpu",
    )
    g = torch.Generator().manual_seed(0)
    batch = prior.sample(2, generator=g)
    assert batch.f_signal is not None
    assert batch.f_signal.shape == batch.y.shape == (2, 64)
    assert torch.isfinite(batch.f_signal).all()


def test_non_privileged_batch_has_no_f_signal():
    prior = LearnableHPPrior(
        cfg=LearnableHPConfig(),
        prior_cfg=PriorConfig(task="regression", batch_size=2, max_seq_len=32, privileged=False),
        device="cpu",
    )
    g = torch.Generator().manual_seed(0)
    batch = prior.sample(2, generator=g)
    assert batch.f_signal is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `conda run -n tabzz python -m pytest tests/test_learnable_hp_prior.py -v`
Expected: FAIL — `assert batch.f_signal is not None` (currently always `None`).

- [ ] **Step 3: Implement the privileged generation branch**

In `src/tabzz/priors/learnable_hp_prior.py`, in `sample()`, replace the Phase A `_gen` closure and its call site (the `else:` block at lines ~241-268) so privileged generation returns a 4-tuple. Replace:

```python
        else:
            # Phase A: no grad, parallelisable.
            def _gen(hp_dict: dict, nf: int) -> tuple:
                return generate_scm_dataset(
                    hp_dict=hp_dict,
                    seq_len=seq_len,
                    num_features=nf,
                    train_size=train_size,
                    max_features=cfg.max_features,
                    max_classes=cfg.max_classes,
                    device="cpu",
                    task=cfg.task,
                    reparam=False,
                )
```

with:

```python
        else:
            # Phase A: no grad, parallelisable.
            def _gen(hp_dict: dict, nf: int) -> tuple:
                return generate_scm_dataset(
                    hp_dict=hp_dict,
                    seq_len=seq_len,
                    num_features=nf,
                    train_size=train_size,
                    max_features=cfg.max_features,
                    max_classes=cfg.max_classes,
                    device="cpu",
                    task=cfg.task,
                    reparam=False,
                    privileged=cfg.privileged,
                    mc_samples=cfg.privileged_mc_samples,
                )
```

Then update the unpacking + batch assembly. Replace:

```python
        X_list, y_list, d_list = zip(*results)

        X = torch.stack(list(X_list)).to(self.device)                         # (B, T, H)
        y = torch.stack(list(y_list)).to(self.device)                         # (B, T)
        d = torch.stack(list(d_list)).to(self.device)                         # (B,)
```

with:

```python
        if cfg.privileged and not self.reparam:
            X_list, y_list, d_list, f_list = zip(*results)
            f_signal = torch.stack(list(f_list)).to(self.device).float()      # (B, T)
        else:
            X_list, y_list, d_list = zip(*results)
            f_signal = None

        X = torch.stack(list(X_list)).to(self.device)                         # (B, T, H)
        y = torch.stack(list(y_list)).to(self.device)                         # (B, T)
        d = torch.stack(list(d_list)).to(self.device)                         # (B,)
```

Finally add `f_signal=f_signal` to the returned `SyntheticBatch(...)`:

```python
        return SyntheticBatch(
            X=X.float(),
            y=y_out,
            d=d.long(),
            seq_lens=seq_lens,
            train_sizes=train_sizes,
            task=cfg.task,
            f_signal=f_signal,
        )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `conda run -n tabzz python -m pytest tests/test_learnable_hp_prior.py -v`
Expected: PASS (both tests).

- [ ] **Step 5: Commit**

```bash
git add src/tabzz/priors/learnable_hp_prior.py tests/test_learnable_hp_prior.py
git commit -m "feat(prior): LearnableHPPrior emits f_signal when PriorConfig.privileged"
```

---

## Task 7: Guardrails — privileged requires regression, reparam unsupported

**Files:**
- Modify: `tests/test_learnable_hp_prior.py`

Pin the two failure modes so a later change can't silently produce wrong labels.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_learnable_hp_prior.py`:

```python
import pytest


def test_privileged_classification_raises():
    prior = LearnableHPPrior(
        cfg=LearnableHPConfig(),
        prior_cfg=PriorConfig(task="classification", batch_size=1, max_seq_len=32, privileged=True),
        device="cpu",
    )
    g = torch.Generator().manual_seed(0)
    with pytest.raises(ValueError, match="privileged=True requires task='regression'"):
        prior.sample(1, generator=g)


def test_privileged_with_reparam_does_not_emit_f_signal():
    # Phase B (reparam) does not produce privileged labels yet; f_signal stays None
    # rather than silently emitting wrong labels.
    prior = LearnableHPPrior(
        cfg=LearnableHPConfig(),
        prior_cfg=PriorConfig(task="regression", batch_size=1, max_seq_len=32, privileged=True),
        device="cpu",
        reparam=True,
    )
    g = torch.Generator().manual_seed(0)
    batch = prior.sample(1, generator=g)
    assert batch.f_signal is None
```

- [ ] **Step 2: Run tests to verify they fail/pass**

Run: `conda run -n tabzz python -m pytest tests/test_learnable_hp_prior.py -v`
Expected: `test_privileged_classification_raises` PASSES (the guard added in Task 5 raises). `test_privileged_with_reparam_does_not_emit_f_signal` PASSES (Task 6's `cfg.privileged and not self.reparam` guard keeps `f_signal=None`). If either fails, the guard wiring is wrong — fix before proceeding.

- [ ] **Step 3: No new implementation expected**

If `test_privileged_with_reparam_does_not_emit_f_signal` fails because the reparam path crashes (the reparam `_gen` returns a 3-tuple but privileged unpacking expects 4), confirm the Task 6 guard uses `cfg.privileged and not self.reparam` so the reparam branch keeps the 3-tuple unpacking. No code change otherwise.

- [ ] **Step 4: Run the full prior test module**

Run: `conda run -n tabzz python -m pytest tests/test_learnable_hp_prior.py -v`
Expected: PASS (all four tests).

- [ ] **Step 5: Commit**

```bash
git add tests/test_learnable_hp_prior.py
git commit -m "test(prior): guard privileged=regression-only and reparam-no-emit"
```

---

## Task 8: Full-suite regression check

**Files:** none (verification only)

- [ ] **Step 1: Run the entire suite**

Run: `conda run -n tabzz python -m pytest tests/ -q`
Expected: all pre-existing tests plus the new ones PASS (~50+ tests). The new `f_signal` field defaults to `None`, so existing `SyntheticBatch` construction and all classification/non-privileged paths are unaffected.

- [ ] **Step 2: If anything fails, fix before continuing**

The most likely breakage is a positional-construction of `SyntheticBatch` somewhere that now collides with the new trailing field — but since `f_signal` has a default and is last, positional construction up to `task` is unaffected. Grep to confirm no caller passes a 7th positional arg:

Run: `conda run -n tabzz python -m pytest tests/ -q 2>&1 | tail -20`

- [ ] **Step 3: Commit (only if a fix was needed)**

```bash
git add -A
git commit -m "fix: reconcile f_signal field with existing SyntheticBatch callers"
```

---

## Self-Review (completed by plan author)

**Spec coverage (Plan 1 slice):**
- Privileged-label extractor (§4) → Tasks 3, 4. Noise-MC M=32 (§3) → config in Task 2, used in Tasks 5/6. ✓
- `f_signal` channel on `SyntheticBatch` (§4 label-carrying batch) → Task 1; `ε* = y − f_signal` derived downstream (Plan 2/3 — not this plan). ✓
- Label emission at generation, same mechanism as (X,y) (§4 label emission) → Task 5 (single coherent `mlp_signal_labels` call). ✓
- `f_τ` mapped into y's standardized space → Task 3 `standardize_like_y` + Task 5 ordering (standardize before `Reg2Cls` mutates). ✓
- Causal accept-bias decision (§3) → extractor handles both `is_causal` branches with `ℓ★`-agnostic raw labels (the bias lives in Plan 3's `ℓ★=0`, not here). ✓
- MLP-SCM only / Tree deferred (Plan-1 scope) → Task 5 forces `"mlp_scm"`; guard tests in Task 7.

**Deferred to later plans (intentionally out of Plan 1):** two heads + convolution + decoupled loss (Plan 2); `SignalCRPS`, `SignalRegretBaseline`, `I(D)` logging, L3 cell, integration run (Plan 3); Tree-SCM privileged extraction (Plan 1.x follow-up); reparam privileged labels.

**Placeholder scan:** none — every step has runnable code/commands.

**Type consistency:** `mlp_signal_labels(scm, M) -> (X_raw, y_raw, f_raw)` and `standardize_like_y(f_raw, y_raw) -> f_std` are referenced identically in Tasks 3/4/5; `generate_scm_dataset(..., privileged, mc_samples)` 4-tuple matches `LearnableHPPrior` unpacking in Task 6; `SyntheticBatch.f_signal` field name consistent across Tasks 1/6/7.
