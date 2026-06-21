# Decoupled ICL — Plan 2: Two-Head Model + Decoupled Loss Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give the regression model two CRPS quantile heads — a per-query **signal head** `Q^f` and a per-dataset **noise head** `Q^ν` — and a 3-term decoupled CRPS loss `L = CRPS(q^y, y) + λ_f·CRPS(Q^f, f_τ) + λ_ν·CRPS(Q^ν, ε*)` where `q^y = Q^f ∗ Q^ν` is formed by sample-space convolution.

**Architecture:** A `DecoupledHead` (two `MonotoneQuantileHead`s) replaces TabICL's `icl_predictor.decoder` via an adapter, returning a concatenated `(B, T, 2m)` tensor (signal ‖ noise) so TabICL's existing `out[:, train_size:]` row-slice keeps working untouched. The loss splits the last dim, scores the signal head against the privileged `f_τ` (`batch.f_signal`) and the noise head against the realized `ε* = y − f_τ`, and scores the convolution `y⁽ˢ⁾ = Q^f(U) + Q^ν(V)` against `y` with an energy-form CRPS. All terms use CRPS; the loss returns `(B,)` unreduced.

**Tech Stack:** PyTorch 2.10, Python 3.13, pytest, conda env `tabzz`. Base branch `decoupled-icl` (Plan 1 merged: `SyntheticBatch.f_signal` exists). Vendored TabICL reached only through `src/tabzz/adapters/`.

**Spec:** `docs/superpowers/specs/2026-06-20-decoupled-icl-design.md` (§3 quantile+CRPS + per-dataset noise head + λ defaults; §4 two heads / convolution / decoupled loss; §5 head wiring).

---

## Background the executor needs

- `MonotoneQuantileHead(d_model, num_quantiles)` (`src/tabzz/losses/monotone_head.py`): maps `(..., d_model) → (..., num_quantiles)`, **non-decreasing** along the last axis by construction (median-anchored softplus increments). `num_quantiles` MUST be odd. `forward(src)` returns the quantiles.
- `install_monotone_head(module)` (`src/tabzz/adapters/tabicl_head.py`): swaps `module.icl_predictor.decoder` (a `nn.Sequential(Linear(d_model, 2*d_model), GELU, Linear(2*d_model, num_quantiles))`) for a `MonotoneQuantileHead`. Reads `decoder[0].in_features` (=d_model) and `decoder[-1].out_features` (=num_quantiles).
- **The decoder seam (critical):** in training, `ICLearning._icl_predictions` (`third_party/.../learning.py:273`) computes `src = tf_icl(R)` of shape `(B, T, d_model)` then `out = self.decoder(src)`; `ICLearning.forward` (`:537-538`) then does `out = out[:, train_size:]`. So a replacement decoder is called on `(B, T, d_model)` and its output is **row-sliced** `[:, train_size:]`. Therefore the replacement MUST return a plain tensor whose dim-1 is rows (a dataclass/tuple would break the slice). We return `(B, T, 2·num_quantiles)`.
- `crps_from_quantiles(q, y, tau)` (`src/tabzz/losses/crps.py:26`): CRPS of a quantile prediction `q (..., m)` against scalar targets `y (...)` at levels `tau (m,)`, returns `(...)`. `CRPSLoss` builds `tau = torch.linspace(0, 1, num_quantiles + 2)[1:-1]`.
- `SyntheticBatch.f_signal` is `(B, T)` or `None`. `train_sizes.min()` is the split (CLAUDE.md invariant).
- `Loss.__call__(logits, batch) -> (B,)` unreduced (`src/tabzz/interfaces/loss.py`).

**Invariants:** only `adapters/` imports tabicl (the new `losses/` files import only torch + tabzz; the adapter swap touches only `module.icl_predictor.decoder`); no `third_party/` edits; the decoupled model is **training-only** (uses `forward_train`; inference forward is not supported with the two-head decoder — out of scope).

---

## File Structure

- **Create** `src/tabzz/losses/quantile_ops.py` — `sample_from_quantiles(q, tau, u)` (inverse-CDF sampler) + `energy_crps(samples, target)`. Pure tensor ops, no model state.
- **Create** `src/tabzz/losses/decoupled_head.py` — `DecoupledHead(nn.Module)`: two `MonotoneQuantileHead`s + per-dataset noise pooling; returns `(B, T, 2m)`.
- **Modify** `src/tabzz/adapters/tabicl_head.py` — add `install_decoupled_head(module)` mirroring `install_monotone_head`.
- **Modify** `src/tabzz/config/base.py` — add `ModelConfig.decoupled_head: bool = False`.
- **Modify** `src/tabzz/adapters/tabicl_model.py` — install the decoupled head when `cfg.decoupled_head`.
- **Create** `src/tabzz/losses/decoupled.py` — `split_decoupled(pred, num_quantiles)` + `DecoupledLoss(Loss)` (3-term CRPS).
- **Modify** `src/tabzz/losses/registry.py` — register `"decoupled"`.
- **Create** `tests/test_quantile_ops.py`, `tests/test_decoupled_head.py`, `tests/test_decoupled_loss.py`.
- **Modify** `tests/test_tabicl_head.py` (or create `tests/test_decoupled_model.py`) — model wiring shape test.

---

## Task 1: Quantile sampling + energy CRPS utilities

**Files:**
- Create: `src/tabzz/losses/quantile_ops.py`
- Test: `tests/test_quantile_ops.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_quantile_ops.py`:

```python
import torch

from tabzz.losses.quantile_ops import sample_from_quantiles, energy_crps


def _tau(m: int) -> torch.Tensor:
    return torch.linspace(0.0, 1.0, m + 2)[1:-1]


def test_sample_from_uniform_quantiles_recovers_u():
    # If the quantile function is the identity (q_j = tau_j), the distribution is
    # Uniform(0,1) and inverse-CDF sampling at u returns ~u.
    m = 99
    tau = _tau(m)
    q = tau.clone().expand(4, m)          # (B=4, m)
    u = torch.rand(4, 50)
    s = sample_from_quantiles(q, tau, u)
    assert s.shape == (4, 50)
    assert torch.allclose(s, u, atol=1e-2)


def test_sample_is_monotonic_in_u():
    m = 51
    tau = _tau(m)
    q = torch.cumsum(torch.rand(1, m).abs() + 0.1, dim=-1).expand(2, m)  # increasing
    u = torch.linspace(0.05, 0.95, 20).expand(2, 20)
    s = sample_from_quantiles(q, tau, u)
    assert (s[:, 1:] - s[:, :-1] >= -1e-5).all()


def test_energy_crps_zero_when_samples_equal_target():
    target = torch.tensor([1.5, -2.0])
    samples = target.unsqueeze(-1).expand(2, 16).clone()
    crps = energy_crps(samples, target)
    assert crps.shape == (2,)
    assert torch.allclose(crps, torch.zeros(2), atol=1e-6)


def test_energy_crps_matches_point_prediction_abs_error():
    # A point predictor (all samples equal c) has CRPS = |c - y|.
    target = torch.tensor([0.0, 3.0])
    c = torch.tensor([1.0, 1.0])
    samples = c.unsqueeze(-1).expand(2, 8).clone()
    crps = energy_crps(samples, target)
    assert torch.allclose(crps, (c - target).abs(), atol=1e-6)
```

- [ ] **Step 2: Run to verify it fails**

Run: `conda run -n tabzz python -m pytest tests/test_quantile_ops.py -v`
Expected: FAIL — `ModuleNotFoundError: tabzz.losses.quantile_ops`.

- [ ] **Step 3: Implement**

Create `src/tabzz/losses/quantile_ops.py`:

```python
import torch
from torch import Tensor


def sample_from_quantiles(q: Tensor, tau: Tensor, u: Tensor) -> Tensor:
    """Inverse-CDF sample from a quantile function via linear interpolation.

    Treats `q` as the values of a (non-decreasing) quantile function at levels
    `tau`, and returns its value at each requested level `u` by linear
    interpolation between the bracketing knots. Differentiable w.r.t. `q` (the
    interpolation weights depend only on the constants `u`, `tau`).

    Args:
        q: Quantile values of shape (*batch, m), non-decreasing along the last axis.
        tau: Levels of shape (m,), strictly increasing in (0, 1).
        u: Query levels of shape (*batch, S), values in (0, 1).

    Returns:
        Sampled values of shape (*batch, S).
    """
    m = tau.shape[0]
    uc = u.clamp(min=float(tau[0]), max=float(tau[-1]))
    idx = torch.searchsorted(tau, uc.contiguous(), right=True).clamp(1, m - 1)  # (*batch, S)
    lo = idx - 1
    tau_lo = tau[lo]
    tau_hi = tau[idx]
    q_lo = torch.gather(q, -1, lo)
    q_hi = torch.gather(q, -1, idx)
    w = (uc - tau_lo) / (tau_hi - tau_lo).clamp(min=1e-12)
    return q_lo + w * (q_hi - q_lo)


def energy_crps(samples: Tensor, target: Tensor) -> Tensor:
    """CRPS of an empirical (sample) predictive via the energy estimator.

    CRPS(F, t) ≈ mean_s|z_s − t| − ½·mean_{s,s'}|z_s − z_{s'}| (Gneiting & Raftery
    2007). Strictly proper. Used to score the convolution predictive
    q^y = Q^f ∗ Q^ν, whose samples are drawn in sample space.

    Args:
        samples: Predictive samples of shape (*batch, S).
        target: Observations of shape (*batch).

    Returns:
        Per-element CRPS of shape (*batch), non-negative up to estimator noise.
    """
    term1 = (samples - target.unsqueeze(-1)).abs().mean(dim=-1)
    diff = (samples.unsqueeze(-1) - samples.unsqueeze(-2)).abs()
    term2 = 0.5 * diff.mean(dim=(-1, -2))
    return term1 - term2
```

- [ ] **Step 4: Run to verify it passes**

Run: `conda run -n tabzz python -m pytest tests/test_quantile_ops.py -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add src/tabzz/losses/quantile_ops.py tests/test_quantile_ops.py
git commit -m "feat(losses): quantile inverse-CDF sampler + energy-CRPS estimator"
```

---

## Task 2: `DecoupledHead` module

**Files:**
- Create: `src/tabzz/losses/decoupled_head.py`
- Test: `tests/test_decoupled_head.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_decoupled_head.py`:

```python
import torch

from tabzz.losses.decoupled_head import DecoupledHead


def test_output_shape_is_2m():
    head = DecoupledHead(d_model=16, num_quantiles=99)
    src = torch.randn(3, 20, 16)          # (B, T, d_model)
    out = head(src)
    assert out.shape == (3, 20, 2 * 99)


def test_both_halves_non_crossing():
    head = DecoupledHead(d_model=16, num_quantiles=99)
    src = torch.randn(2, 10, 16)
    out = head(src)
    signal_q = out[..., :99]
    noise_q = out[..., 99:]
    assert (signal_q[..., 1:] - signal_q[..., :-1] >= -1e-5).all()
    assert (noise_q[..., 1:] - noise_q[..., :-1] >= -1e-5).all()


def test_noise_head_is_per_dataset_identical_across_rows():
    # Q^ν is conditioned on the whole dataset (pooled), so its quantiles must be
    # identical across rows within a dataset.
    head = DecoupledHead(d_model=16, num_quantiles=51)
    src = torch.randn(2, 12, 16)
    out = head(src)
    noise_q = out[..., 51:]               # (B, T, m)
    assert torch.allclose(noise_q[:, 0, :], noise_q[:, 7, :], atol=1e-6)
```

- [ ] **Step 2: Run to verify it fails**

Run: `conda run -n tabzz python -m pytest tests/test_decoupled_head.py -v`
Expected: FAIL — `ModuleNotFoundError: tabzz.losses.decoupled_head`.

- [ ] **Step 3: Implement**

Create `src/tabzz/losses/decoupled_head.py`:

```python
import torch
from torch import Tensor, nn

from tabzz.losses.monotone_head import MonotoneQuantileHead


class DecoupledHead(nn.Module):
    """Two monotone quantile heads: a per-query signal head and a per-dataset noise head.

    Drop-in replacement for TabICL's `ICLearning.decoder`. Given the ICL
    representation `src` of shape (B, T, d_model), returns the concatenation
    (B, T, 2·num_quantiles) of:
      - `Q^f`: the per-query signal predictive (first `num_quantiles` columns);
      - `Q^ν`: the per-dataset noise predictive (last `num_quantiles` columns),
        computed from the mean-pooled representation and broadcast across rows.

    The concatenated tensor keeps dim-1 as rows so TabICL's downstream
    `out[:, train_size:]` slice works unchanged. The caller splits the last dim
    via `split_decoupled`.

    Args:
        d_model: Input feature dimension of the ICL representation.
        num_quantiles: Number of quantile levels per head. Must be odd.
    """

    def __init__(self, d_model: int, num_quantiles: int) -> None:
        super().__init__()
        self.num_quantiles = num_quantiles
        self.signal_head = MonotoneQuantileHead(d_model, num_quantiles)
        self.noise_head = MonotoneQuantileHead(d_model, num_quantiles)

    def forward(self, src: Tensor) -> Tensor:
        """Map ICL representations to concatenated signal+noise quantiles.

        Args:
            src: Representation of shape (B, T, d_model).

        Returns:
            Tensor of shape (B, T, 2·num_quantiles): signal quantiles followed by
            the per-dataset noise quantiles broadcast across the T rows.
        """
        signal_q = self.signal_head(src)                       # (B, T, m)
        pooled = src.mean(dim=1, keepdim=True)                 # (B, 1, d_model)
        noise_q = self.noise_head(pooled)                      # (B, 1, m)
        noise_q = noise_q.expand(-1, src.shape[1], -1)         # (B, T, m)
        return torch.cat([signal_q, noise_q], dim=-1)          # (B, T, 2m)
```

- [ ] **Step 4: Run to verify it passes**

Run: `conda run -n tabzz python -m pytest tests/test_decoupled_head.py -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add src/tabzz/losses/decoupled_head.py tests/test_decoupled_head.py
git commit -m "feat(losses): DecoupledHead (per-query signal + per-dataset noise heads)"
```

---

## Task 3: Adapter `install_decoupled_head` + model wiring

**Files:**
- Modify: `src/tabzz/adapters/tabicl_head.py`
- Modify: `src/tabzz/config/base.py` (`ModelConfig`)
- Modify: `src/tabzz/adapters/tabicl_model.py:56-57`
- Test: `tests/test_decoupled_model.py` (create)

- [ ] **Step 1: Write the failing test**

Create `tests/test_decoupled_model.py`:

```python
import torch

from tabzz.config.base import ModelConfig
from tabzz.adapters.tabicl_model import TabICLModel
from tabzz.interfaces.dataset import SyntheticBatch


def _batch(B=2, T=16, H=4, train=8):
    return SyntheticBatch(
        X=torch.randn(B, T, H),
        y=torch.randn(B, T),
        d=torch.full((B,), H, dtype=torch.long),
        seq_lens=torch.full((B,), T, dtype=torch.long),
        train_sizes=torch.full((B,), train, dtype=torch.long),
        task="regression",
    )


def test_decoupled_model_forward_returns_2m():
    cfg = ModelConfig.tiny()
    cfg.task = "regression"
    cfg.num_quantiles = 99
    cfg.decoupled_head = True
    model = TabICLModel(cfg, device="cpu")
    out = model.forward_train(_batch())
    # (B, test_size, 2 * num_quantiles); test_size = T - train = 8
    assert out.shape == (2, 8, 2 * 99)


def test_non_decoupled_model_unchanged():
    cfg = ModelConfig.tiny()
    cfg.task = "regression"
    cfg.num_quantiles = 99
    cfg.decoupled_head = False
    model = TabICLModel(cfg, device="cpu")
    out = model.forward_train(_batch())
    assert out.shape == (2, 8, 99)        # single monotone head
```

- [ ] **Step 2: Run to verify it fails**

Run: `conda run -n tabzz python -m pytest tests/test_decoupled_model.py -v`
Expected: FAIL — `AttributeError: 'ModelConfig' object has no attribute 'decoupled_head'`.

- [ ] **Step 3: Implement**

(a) In `src/tabzz/config/base.py`, in `ModelConfig`, add after the `monotone_head` field:

```python
    monotone_head: bool = True     # D2: non-crossing head (False = TabICL's
    # independent-quantile decoder, crossing possible) — for head ablations.
    decoupled_head: bool = False   # decoupled ICL: install signal+noise heads
    # (overrides monotone_head when True; regression only, training-only).
```

(b) In `src/tabzz/adapters/tabicl_head.py`, add at the top with the existing import:

```python
from tabzz.losses.monotone_head import MonotoneQuantileHead
from tabzz.losses.decoupled_head import DecoupledHead
```

and append this function:

```python
def install_decoupled_head(module) -> None:
    """Replace TabICL's quantile decoder with a DecoupledHead (signal + noise).

    Mirrors `install_monotone_head` but installs two monotone quantile heads
    whose outputs are concatenated to (B, T, 2*num_quantiles). The decoupled
    model is training-only — the InferenceManager path is not supported.

    Args:
        module: A TabICL `nn.Module` built with `max_classes=0` (regression).

    Raises:
        ValueError: If the module is not in regression mode (no quantile decoder).
    """
    if getattr(module, "max_classes", None) != 0:
        raise ValueError("install_decoupled_head requires a regression TabICL (max_classes=0)")
    decoder = module.icl_predictor.decoder
    d_model = decoder[0].in_features
    num_quantiles = decoder[-1].out_features
    device = next(module.parameters()).device
    module.icl_predictor.decoder = DecoupledHead(d_model, num_quantiles).to(device)
```

(c) In `src/tabzz/adapters/tabicl_model.py`, replace the head-install block (currently lines ~56-57):

```python
        if is_regression and getattr(cfg, "monotone_head", True):
            install_monotone_head(self.module)
```

with:

```python
        if is_regression:
            if getattr(cfg, "decoupled_head", False):
                from tabzz.adapters.tabicl_head import install_decoupled_head
                install_decoupled_head(self.module)
            elif getattr(cfg, "monotone_head", True):
                install_monotone_head(self.module)
```

- [ ] **Step 4: Run to verify it passes**

Run: `conda run -n tabzz python -m pytest tests/test_decoupled_model.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add src/tabzz/adapters/tabicl_head.py src/tabzz/config/base.py src/tabzz/adapters/tabicl_model.py tests/test_decoupled_model.py
git commit -m "feat(adapters): install_decoupled_head + ModelConfig.decoupled_head wiring"
```

---

## Task 4: `DecoupledLoss` (3-term CRPS) + `split_decoupled`

**Files:**
- Create: `src/tabzz/losses/decoupled.py`
- Test: `tests/test_decoupled_loss.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_decoupled_loss.py`:

```python
import torch

from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.losses.decoupled import DecoupledLoss, split_decoupled


def _const_pred(B, test, m, signal_c, noise_c):
    # Build a (B, test, 2m) prediction whose signal head is the point mass at
    # signal_c and noise head the point mass at noise_c (all quantiles equal).
    signal_q = torch.full((B, test, m), float(signal_c))
    noise_q = torch.full((B, test, m), float(noise_c))
    return torch.cat([signal_q, noise_q], dim=-1)


def _batch_with_signal(B, T, train, y, f):
    return SyntheticBatch(
        X=torch.zeros(B, T, 3),
        y=y,
        d=torch.full((B,), 3, dtype=torch.long),
        seq_lens=torch.full((B,), T, dtype=torch.long),
        train_sizes=torch.full((B,), train, dtype=torch.long),
        task="regression",
        f_signal=f,
    )


def test_split_decoupled_halves():
    pred = torch.randn(2, 5, 2 * 99)
    sig, noi = split_decoupled(pred, 99)
    assert sig.shape == (2, 5, 99)
    assert noi.shape == (2, 5, 99)
    assert torch.equal(sig, pred[..., :99])
    assert torch.equal(noi, pred[..., 99:])


def test_decoupled_loss_returns_unreduced_B():
    B, T, train, m = 3, 12, 6, 99
    y = torch.randn(B, T)
    f = torch.randn(B, T)
    batch = _batch_with_signal(B, T, train, y, f)
    pred = torch.randn(B, T - train, 2 * m)
    loss = DecoupledLoss(num_quantiles=m, num_conv_samples=16)
    out = loss(pred, batch)
    assert out.shape == (B,)
    assert torch.isfinite(out).all()


def test_decoupled_loss_exact_components():
    # Signal head = point mass at f (constant f), noise = point mass 0.
    # Two EXACT properties (avoid the quantile-integral tail truncation that makes
    # the noise term only approximately |eps|):
    #   (1) obs-only loss (lambda_f=lambda_nu=0): convolution is the point mass at
    #       f, so its energy CRPS is exactly |f - y| = 3.
    #   (2) the signal term is exactly 0 (point mass at f scored against f), so
    #       cranking lambda_f does not change the loss.
    B, T, train, m = 2, 8, 4, 51
    f_val, y_val = 2.0, 5.0
    y = torch.full((B, T), y_val)
    f = torch.full((B, T), f_val)
    batch = _batch_with_signal(B, T, train, y, f)
    pred = _const_pred(B, T - train, m, signal_c=f_val, noise_c=0.0)

    loss_obs = DecoupledLoss(num_quantiles=m, lambda_f=0.0, lambda_nu=0.0, num_conv_samples=8)
    torch.manual_seed(0)
    out_obs = loss_obs(pred, batch)
    assert torch.allclose(out_obs, torch.full((B,), 3.0), atol=1e-5)

    loss_sig = DecoupledLoss(num_quantiles=m, lambda_f=1000.0, lambda_nu=0.0, num_conv_samples=8)
    torch.manual_seed(0)
    out_sig = loss_sig(pred, batch)
    assert torch.allclose(out_sig, out_obs, atol=1e-5)  # signal term contributes exactly 0


def test_requires_f_signal():
    B, T, train, m = 2, 8, 4, 51
    batch = SyntheticBatch(
        X=torch.zeros(B, T, 3), y=torch.randn(B, T),
        d=torch.full((B,), 3, dtype=torch.long),
        seq_lens=torch.full((B,), T, dtype=torch.long),
        train_sizes=torch.full((B,), train, dtype=torch.long),
        task="regression",  # f_signal defaults None
    )
    pred = torch.randn(B, T - train, 2 * m)
    loss = DecoupledLoss(num_quantiles=m)
    import pytest
    with pytest.raises(ValueError, match="requires batch.f_signal"):
        loss(pred, batch)
```

- [ ] **Step 2: Run to verify it fails**

Run: `conda run -n tabzz python -m pytest tests/test_decoupled_loss.py -v`
Expected: FAIL — `ModuleNotFoundError: tabzz.losses.decoupled`.

- [ ] **Step 3: Implement**

Create `src/tabzz/losses/decoupled.py`:

```python
import torch
from torch import Tensor

from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.interfaces.loss import Loss
from tabzz.losses.crps import crps_from_quantiles
from tabzz.losses.quantile_ops import sample_from_quantiles, energy_crps


def split_decoupled(prediction: Tensor, num_quantiles: int) -> tuple[Tensor, Tensor]:
    """Split a DecoupledHead output into (signal_q, noise_q).

    Args:
        prediction: Tensor of shape (..., 2*num_quantiles) from DecoupledHead.
        num_quantiles: Number of quantile levels per head.

    Returns:
        (signal_q, noise_q), each (..., num_quantiles).
    """
    return prediction[..., :num_quantiles], prediction[..., num_quantiles:]


class DecoupledLoss(Loss):
    """Three-term decoupled CRPS loss (per-dataset, unreduced).

    L = CRPS(q^y, y) + λ_f·CRPS(Q^f, f_τ) + λ_ν·CRPS(Q^ν, ε*), where:
      - Q^f, Q^ν are the signal/noise quantile heads (split from `prediction`);
      - f_τ = batch.f_signal (privileged noiseless signal); ε* = y − f_τ;
      - q^y = Q^f ∗ Q^ν is the convolution, scored by an energy-form CRPS on
        sample-space draws y⁽ˢ⁾ = Q^f(U) + Q^ν(V).

    Returns (B,) — reduction is the caller's job. Requires privileged batches
    (batch.f_signal not None).

    Args:
        num_quantiles: Quantile levels per head (matches the model). Must be odd.
        lambda_f: Weight on the signal-supervision term (paper default 1.0).
        lambda_nu: Weight on the noise-supervision term (paper default 0.1).
        num_conv_samples: Sample count S for the convolution's energy CRPS.
    """

    is_strictly_proper = True

    def __init__(
        self,
        num_quantiles: int = 999,
        lambda_f: float = 1.0,
        lambda_nu: float = 0.1,
        num_conv_samples: int = 64,
    ) -> None:
        self.num_quantiles = num_quantiles
        self.lambda_f = lambda_f
        self.lambda_nu = lambda_nu
        self.num_conv_samples = num_conv_samples
        self.tau = torch.linspace(0.0, 1.0, num_quantiles + 2)[1:-1]  # (m,)

    def __call__(self, prediction: Tensor, batch: SyntheticBatch) -> Tensor:
        """Compute the 3-term decoupled CRPS per dataset.

        Args:
            prediction: DecoupledHead output (B, test_size, 2*num_quantiles).
            batch: SyntheticBatch with continuous `y` and privileged `f_signal`.

        Returns:
            Per-dataset loss of shape (B,). No reduction across datasets.

        Raises:
            ValueError: If batch.f_signal is None.
        """
        if batch.f_signal is None:
            raise ValueError(
                "DecoupledLoss requires batch.f_signal (privileged signal labels). "
                "Use a PriorConfig(privileged=True) generator."
            )
        device = prediction.device
        signal_q, noise_q = split_decoupled(prediction, self.num_quantiles)  # (B,test,m) each
        B, test_size, _ = signal_q.shape
        train_size = int(batch.train_sizes.min().item())
        sl = slice(train_size, train_size + test_size)
        y_test = batch.y[:, sl].to(device)                 # (B, test)
        f_test = batch.f_signal[:, sl].to(device)          # (B, test)
        eps_test = y_test - f_test                         # (B, test)
        tau = self.tau.to(device)

        signal_crps = crps_from_quantiles(signal_q, f_test, tau).mean(dim=1)   # (B,)
        noise_crps = crps_from_quantiles(noise_q, eps_test, tau).mean(dim=1)   # (B,)

        S = self.num_conv_samples
        u = torch.rand(B, test_size, S, device=device)
        v = torch.rand(B, test_size, S, device=device)
        f_s = sample_from_quantiles(signal_q, tau, u)      # (B, test, S)
        eps_s = sample_from_quantiles(noise_q, tau, v)     # (B, test, S)
        y_s = f_s + eps_s                                  # (B, test, S)
        obs_crps = energy_crps(y_s, y_test).mean(dim=1)    # (B,)

        return obs_crps + self.lambda_f * signal_crps + self.lambda_nu * noise_crps
```

- [ ] **Step 4: Run to verify it passes**

Run: `conda run -n tabzz python -m pytest tests/test_decoupled_loss.py -v`
Expected: PASS (4 tests). Note `test_decoupled_loss_exact_components` asserts two tail-free exact properties: obs-only loss = `|f−y|=3` (the convolution of two point masses is the point mass `f`, whose energy CRPS is exact), and the signal term contributes exactly 0 (point mass at `f` scored against `f`). It deliberately avoids asserting the noise term's value, because `crps_from_quantiles` integrates over `tau ∈ (0,1)` and slightly under-counts a point-mass CRPS via tail truncation.

- [ ] **Step 5: Commit**

```bash
git add src/tabzz/losses/decoupled.py tests/test_decoupled_loss.py
git commit -m "feat(losses): DecoupledLoss (3-term CRPS) + split_decoupled"
```

---

## Task 5: Register `"decoupled"` in the loss factory

**Files:**
- Modify: `src/tabzz/losses/registry.py`
- Test: `tests/test_registry.py` (append)

- [ ] **Step 1: Write the failing test**

Append to `tests/test_registry.py`:

```python
def test_make_loss_decoupled():
    from tabzz.losses.registry import make_loss
    from tabzz.losses.decoupled import DecoupledLoss
    loss = make_loss("decoupled", num_quantiles=99, lambda_nu=0.1)
    assert isinstance(loss, DecoupledLoss)
    assert loss.num_quantiles == 99
    assert loss.lambda_nu == 0.1
```

- [ ] **Step 2: Run to verify it fails**

Run: `conda run -n tabzz python -m pytest tests/test_registry.py::test_make_loss_decoupled -v`
Expected: FAIL — `ValueError: Unknown loss 'decoupled'`.

- [ ] **Step 3: Implement**

In `src/tabzz/losses/registry.py`, add the import and branch:

```python
from tabzz.losses.crps import CRPSLoss
from tabzz.losses.nll import NLLLoss
from tabzz.losses.decoupled import DecoupledLoss
```

and inside `make_loss`, before the final `raise`:

```python
    if name == "decoupled":
        return DecoupledLoss(**kwargs)
```

Also update the docstring's `name:` line to mention `"decoupled"`.

- [ ] **Step 4: Run to verify it passes**

Run: `conda run -n tabzz python -m pytest tests/test_registry.py -v`
Expected: PASS (all, including the new test).

- [ ] **Step 5: Commit**

```bash
git add src/tabzz/losses/registry.py tests/test_registry.py
git commit -m "feat(losses): register 'decoupled' in make_loss factory"
```

---

## Task 6: End-to-end integration (model + loss + one backward step)

**Files:**
- Modify: `tests/test_decoupled_model.py` (append)

- [ ] **Step 1: Write the failing test**

Append to `tests/test_decoupled_model.py`:

```python
def test_decoupled_model_loss_backward_step():
    import torch
    from tabzz.losses.decoupled import DecoupledLoss

    cfg = ModelConfig.tiny()
    cfg.task = "regression"
    cfg.num_quantiles = 99
    cfg.decoupled_head = True
    model = TabICLModel(cfg, device="cpu")

    B, T, H, train = 2, 16, 4, 8
    batch = SyntheticBatch(
        X=torch.randn(B, T, H),
        y=torch.randn(B, T),
        d=torch.full((B,), H, dtype=torch.long),
        seq_lens=torch.full((B,), T, dtype=torch.long),
        train_sizes=torch.full((B,), train, dtype=torch.long),
        task="regression",
        f_signal=torch.randn(B, T),
    )
    loss_fn = DecoupledLoss(num_quantiles=99, num_conv_samples=16)
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=1e-3)

    pred = model.forward_train(batch)            # (B, test, 2*99)
    per = loss_fn(pred, batch)                   # (B,)
    assert per.shape == (B,)
    loss = per.mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    # at least one trainable parameter received a finite gradient
    grads = [p.grad for p in model.trainable_parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)
    opt.step()
```

- [ ] **Step 2: Run to verify it fails or passes**

Run: `conda run -n tabzz python -m pytest tests/test_decoupled_model.py::test_decoupled_model_loss_backward_step -v`
Expected: PASS (Tasks 3 + 4 already provide everything). If it FAILS because no gradient reaches the heads, that indicates a real wiring break (e.g. the convolution detached the graph) — investigate before proceeding; do not weaken the assertion.

- [ ] **Step 3: No new implementation expected**

This is an integration guard over Tasks 1-5. If gradients are missing, confirm `sample_from_quantiles` keeps `q` in the graph (it gathers from `q`, so grad flows) and that `forward_train` returns the head output directly.

- [ ] **Step 4: Run the module**

Run: `conda run -n tabzz python -m pytest tests/test_decoupled_model.py -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add tests/test_decoupled_model.py
git commit -m "test(decoupled): end-to-end model+loss backward step (finite grads)"
```

---

## Task 7: Full-suite regression check

**Files:** none (verification only)

- [ ] **Step 1: Run the entire suite**

Run: `conda run -n tabzz python -m pytest tests/ -q`
Expected: all pre-existing tests plus the new ones PASS. The decoupled path is opt-in (`decoupled_head=False` by default; `"decoupled"` is a new factory name), so nothing existing changes behavior.

- [ ] **Step 2: If anything fails, fix before continuing**

Likely-only risk: a registry import cycle (`registry.py` importing `decoupled.py` which imports `crps`/`quantile_ops`). Confirm no circular import by running `conda run -n tabzz python -c "from tabzz.losses.registry import make_loss; make_loss('decoupled', num_quantiles=9)"`.

- [ ] **Step 3: Commit (only if a fix was needed)**

```bash
git add -A
git commit -m "fix: reconcile decoupled loss/head with existing modules"
```

---

## Self-Review (completed by plan author)

**Spec coverage (Plan 2 slice):**
- Two heads — per-query signal `Q^f` + per-dataset noise `Q^ν` (§4, §3 noise-head row) → Task 2 (`DecoupledHead`, mean-pool noise, broadcast). ✓
- Sample-space convolution `y⁽ˢ⁾ = Q^f(U) + Q^ν(V)` (§4) → Task 1 (`sample_from_quantiles`) + Task 4 (`DecoupledLoss` obs term). ✓
- 3-term decoupled CRPS, `(B,)` unreduced, all CRPS (§4, §3 latent-head realization) → Task 4. ✓
- λ defaults `λ_f=1, λ_ν=0.1` (§3a) → Task 4 constructor defaults. ✓
- Structured forward output that keeps TabICL's row-slice working (§5) → Task 2 returns `(B,T,2m)` tensor; Task 3 installs it via the decoder seam; `split_decoupled` recovers the heads. ✓
- Registered loss for use by training schemes → Task 5.
- Invariants (only adapters import tabicl; `(B,)` unreduced; `train_sizes.min()`; no third_party edits) honored across tasks. ✓

**Deferred to Plan 3 (intentionally out of Plan 2):** `SignalCRPS` tilt loss, `SignalRegretBaseline`, `I(D)` logging, the L3 "signal-regret" cell, and the AlternatingScheme integration. The decoupled model is training-only here (no inference-forward support) — acceptable, matches the from-scratch pretraining target.

**Placeholder scan:** none — every step has runnable code/commands and exact expected output.

**Type consistency:** `DecoupledHead(d_model, num_quantiles)` returns `(B,T,2m)`; `split_decoupled(pred, num_quantiles) -> (signal_q, noise_q)`; `DecoupledLoss(num_quantiles, lambda_f, lambda_nu, num_conv_samples)`; `sample_from_quantiles(q, tau, u)`; `energy_crps(samples, target)` — names/signatures identical across Tasks 1/2/3/4/5/6.
