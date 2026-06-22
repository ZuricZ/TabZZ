# Decoupled ICL — Plan 3: Signal-Regret Tilt Wiring Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Wire the decoupled signal channel into the adversarial tilt so D1's reward is **signal regret** — the model's CRPS of its signal head `Q^f` against the privileged `f_τ` — proving non-degenerate SNIS weights on the synthetic prior where GBDT-regret was degenerate.

**Architecture:** `TiltedPrior` stays **untouched** — signal mode is pure configuration: `TiltedPrior(loss_fn=SignalCRPS, baseline=SignalRegretBaseline)`. `SignalCRPS` scores the model's signal head (split from the decoupled `(B,T,2m)` output) against `batch.f_signal`, so `TiltedPrior`'s internal `ℓ_θ = CRPS(Q^f, f_τ)`; `SignalRegretBaseline` returns the signal floor `= 0` (accepted-bias decision), giving `excess = signal regret`. The θ-step training loss stays the separate `DecoupledLoss`. `I(D)` informativeness is computed and **logged only**. v1 is constrained to `stop_grad=True` + REINFORCE (φ reuses the cached signal-regret excess).

**Tech Stack:** PyTorch 2.10, Python 3.13, pytest, conda env `tabzz`. Base branch `decoupled-icl` (Plans 1+2 merged: `batch.f_signal`, `DecoupledHead`/`decoupled_head` config, `DecoupledLoss`, `split_decoupled`).

**Spec:** `docs/superpowers/specs/2026-06-20-decoupled-icl-design.md` (§4 signal-regret reward; §6 φ-consistency constraint; §7 no-gate / `I(D)` diagnostic; §3 causal accept-bias). Builds on Plan 1 (`docs/.../2026-06-20-decoupled-icl-1-privileged-labels.md`) and Plan 2 (`docs/.../2026-06-20-decoupled-icl-2-two-head-model.md`).

---

## Background the executor needs

- `TiltedPrior.sample` (`src/tabzz/priors/tilted_prior.py`) computes, per call: `logits = model.forward_train(eval_batch)`; `per_dataset_loss = self.loss_fn(logits, eval_batch)`; `baseline_vals = self.baseline(eval_batch)`; `excess = (per_dataset_loss − baseline_vals).clamp(min=0)`; `weights = snis_weights(excess, beta)`. It returns `WeightedBatch(batch, weights, excess)`. Its `__init__` raises unless, when `baseline.requires_proper_loss` is True, `isinstance(loss_fn, ScoringRule) and loss_fn.is_strictly_proper`. **No edits to this file.**
- `ScoringRule` (`src/tabzz/interfaces/scoring.py`) is a `@runtime_checkable` Protocol: needs `is_strictly_proper: bool` and `__call__(prediction, batch) -> Tensor`.
- The decoupled model (`ModelConfig.decoupled_head=True`) returns `forward_train → (B, test_size, 2·num_quantiles)`. `split_decoupled(pred, m)` (`src/tabzz/losses/decoupled.py`) → `(signal_q, noise_q)`.
- `crps_from_quantiles(q, y, tau)` (`src/tabzz/losses/crps.py`); `tau = linspace(0,1,m+2)[1:-1]`.
- `Baseline` ABC + `OracleBaseline` (returns zeros, `requires_proper_loss=True`) + `make_baseline(name, loss_fn)` live in `src/tabzz/priors/baselines.py`.
- `AlternatingScheme` (`src/tabzz/training/scheme.py`): θ-step uses its own `self.loss_fn`; the tilt uses `TiltedPrior`'s `loss_fn`/`baseline` — they are independent. φ-step reuses `TiltedPrior`'s cached `excess` when `tilt_cfg.stop_grad=True` (the v1 constraint).
- `LearnableHPPrior(prior_cfg=PriorConfig(privileged=True, task="regression", ...))` emits `batch.f_signal`.

**Invariants:** only `adapters/` imports tabicl (these files don't import tabicl); `Loss`/`ScoringRule` return `(B,)`; `train_sizes.min()` split; no `third_party/` edits; `TiltedPrior` and `AlternatingScheme` unchanged (v1 = `stop_grad=True` + REINFORCE).

---

## File Structure

- **Create** `src/tabzz/losses/signal_crps.py` — `SignalCRPS(Loss)`: signal-head CRPS vs `f_τ`.
- **Modify** `src/tabzz/priors/baselines.py` — add `SignalRegretBaseline` + a `"signal_regret"` branch in `make_baseline`.
- **Modify** `src/tabzz/losses/registry.py` — register `"signal_crps"`.
- **Create** `src/tabzz/eval/informativeness.py` — `signal_informativeness(batch)`: per-dataset signal R² (logged diagnostic).
- **Create** `experiments/local/signal_regret_gate.py` — runnable demonstration of the payoff.
- **Create** `tests/test_signal_crps.py`, `tests/test_signal_regret_baseline.py`, `tests/test_informativeness.py`, `tests/test_signal_regret_integration.py`.
- **Modify** `tests/test_registry.py`.

---

## Task 1: `SignalCRPS` tilt loss

**Files:**
- Create: `src/tabzz/losses/signal_crps.py`
- Test: `tests/test_signal_crps.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_signal_crps.py`:

```python
import pytest
import torch

from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.interfaces.scoring import ScoringRule
from tabzz.losses.signal_crps import SignalCRPS


def _batch(B, T, train, y, f):
    return SyntheticBatch(
        X=torch.zeros(B, T, 3), y=y,
        d=torch.full((B,), 3, dtype=torch.long),
        seq_lens=torch.full((B,), T, dtype=torch.long),
        train_sizes=torch.full((B,), train, dtype=torch.long),
        task="regression", f_signal=f,
    )


def test_signal_crps_is_scoring_rule():
    loss = SignalCRPS(num_quantiles=99)
    assert isinstance(loss, ScoringRule)
    assert loss.is_strictly_proper is True


def test_signal_crps_returns_B_and_ignores_noise_half():
    B, T, train, m = 3, 12, 6, 99
    f = torch.randn(B, T)
    batch = _batch(B, T, train, y=torch.randn(B, T), f=f)
    signal_q = torch.randn(B, T - train, m)
    noise_a = torch.cat([signal_q, torch.randn(B, T - train, m)], dim=-1)
    noise_b = torch.cat([signal_q, torch.randn(B, T - train, m)], dim=-1)
    loss = SignalCRPS(num_quantiles=m)
    out_a = loss(noise_a, batch)
    out_b = loss(noise_b, batch)
    assert out_a.shape == (B,)
    # Score depends only on the signal half -> identical despite different noise halves.
    assert torch.allclose(out_a, out_b, atol=1e-6)


def test_signal_crps_zero_when_signal_is_point_mass_at_f():
    B, T, train, m = 2, 8, 4, 51
    f = torch.full((B, T), 2.0)
    batch = _batch(B, T, train, y=torch.randn(B, T), f=f)
    signal_q = torch.full((B, T - train, m), 2.0)
    pred = torch.cat([signal_q, torch.zeros(B, T - train, m)], dim=-1)
    out = SignalCRPS(num_quantiles=m)(pred, batch)
    assert torch.allclose(out, torch.zeros(B), atol=1e-6)


def test_signal_crps_requires_f_signal():
    B, T, train, m = 2, 8, 4, 51
    batch = SyntheticBatch(
        X=torch.zeros(B, T, 3), y=torch.randn(B, T),
        d=torch.full((B,), 3, dtype=torch.long),
        seq_lens=torch.full((B,), T, dtype=torch.long),
        train_sizes=torch.full((B,), train, dtype=torch.long),
        task="regression",
    )
    pred = torch.randn(B, T - train, 2 * m)
    with pytest.raises(ValueError, match="requires batch.f_signal"):
        SignalCRPS(num_quantiles=m)(pred, batch)
```

- [ ] **Step 2: Run to verify it fails**

Run: `conda run -n tabzz python -m pytest tests/test_signal_crps.py -v`
Expected: FAIL — `ModuleNotFoundError: tabzz.losses.signal_crps`.

- [ ] **Step 3: Implement**

Create `src/tabzz/losses/signal_crps.py`:

```python
import torch
from torch import Tensor

from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.interfaces.loss import Loss
from tabzz.losses.crps import crps_from_quantiles
from tabzz.losses.decoupled import split_decoupled


class SignalCRPS(Loss):
    """CRPS of the decoupled model's signal head Q^f against the privileged f_τ.

    This is the D1 *tilt* loss for decoupled ICL: paired with `SignalRegretBaseline`
    (floor 0), `TiltedPrior`'s excess `ℓ_θ − ℓ★` equals the signal regret
    CRPS(Q^f, f_τ). Consumes the decoupled `(B, test, 2*num_quantiles)` output and
    scores only the signal half (the noise half is ignored here). Returns (B,)
    unreduced. Strictly proper (CRPS), so it satisfies the D1×D2 composition guard.

    Args:
        num_quantiles: Quantile levels per head (matches the model). Must be odd.
    """

    is_strictly_proper = True

    def __init__(self, num_quantiles: int = 999) -> None:
        self.num_quantiles = num_quantiles
        self.tau = torch.linspace(0.0, 1.0, num_quantiles + 2)[1:-1]  # (m,)

    def __call__(self, prediction: Tensor, batch: SyntheticBatch) -> Tensor:
        """Score the signal head against f_τ over the test rows.

        Args:
            prediction: Decoupled output (B, test_size, 2*num_quantiles).
            batch: SyntheticBatch with privileged `f_signal`.

        Returns:
            Per-dataset signal CRPS of shape (B,).

        Raises:
            ValueError: If batch.f_signal is None.
        """
        if batch.f_signal is None:
            raise ValueError(
                "SignalCRPS requires batch.f_signal (privileged signal labels). "
                "Use a PriorConfig(privileged=True) generator."
            )
        signal_q, _ = split_decoupled(prediction, self.num_quantiles)  # (B, test, m)
        _, test_size, _ = signal_q.shape
        train_size = int(batch.train_sizes.min().item())
        sl = slice(train_size, train_size + test_size)
        f_test = batch.f_signal[:, sl].to(prediction.device)          # (B, test)
        tau = self.tau.to(prediction.device)
        return crps_from_quantiles(signal_q, f_test, tau).mean(dim=1)  # (B,)
```

- [ ] **Step 4: Run to verify it passes**

Run: `conda run -n tabzz python -m pytest tests/test_signal_crps.py -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add src/tabzz/losses/signal_crps.py tests/test_signal_crps.py
git commit -m "feat(losses): SignalCRPS tilt loss (signal head vs privileged f_τ)"
```

---

## Task 2: `SignalRegretBaseline`

**Files:**
- Modify: `src/tabzz/priors/baselines.py`
- Test: `tests/test_signal_regret_baseline.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_signal_regret_baseline.py`:

```python
import pytest
import torch

from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.losses.signal_crps import SignalCRPS
from tabzz.priors.baselines import SignalRegretBaseline, make_baseline
from tabzz.losses.nll import NLLLoss


def _batch(B=3, T=8):
    return SyntheticBatch(
        X=torch.zeros(B, T, 3), y=torch.randn(B, T),
        d=torch.full((B,), 3, dtype=torch.long),
        seq_lens=torch.full((B,), T, dtype=torch.long),
        train_sizes=torch.full((B,), 4, dtype=torch.long),
        task="regression",
    )


def test_signal_regret_baseline_returns_zeros():
    base = SignalRegretBaseline(SignalCRPS(num_quantiles=9))
    out = base(_batch(B=3))
    assert out.shape == (3,)
    assert torch.allclose(out, torch.zeros(3))
    assert base.requires_proper_loss is True


def test_make_baseline_signal_regret():
    base = make_baseline("signal_regret", SignalCRPS(num_quantiles=9))
    assert isinstance(base, SignalRegretBaseline)


def test_make_baseline_signal_regret_rejects_improper_loss():
    with pytest.raises(ValueError, match="strictly proper"):
        make_baseline("signal_regret", NLLLoss())
```

- [ ] **Step 2: Run to verify it fails**

Run: `conda run -n tabzz python -m pytest tests/test_signal_regret_baseline.py -v`
Expected: FAIL — `ImportError: cannot import name 'SignalRegretBaseline'`.

- [ ] **Step 3: Implement**

In `src/tabzz/priors/baselines.py`, add this class after `OracleBaseline`:

```python
class SignalRegretBaseline(Baseline):
    """Signal-channel floor for decoupled signal regret.

    Under the accepted-bias decision (score the model's signal head against the
    realized noiseless label f_τ without subtracting the cause-identification
    floor), the signal floor is 0, so `TiltedPrior`'s excess `ℓ_θ − ℓ★` equals
    the signal regret CRPS(Q^f, f_τ) directly. Distinct from `OracleBaseline`
    (an observation-channel oracle) so the intent is explicit and a non-zero
    Rao-Blackwell floor can replace it later.

    requires_proper_loss = True: regret is only distance-from-optimal when the
    loss is a strictly proper scoring rule (SignalCRPS qualifies).

    Args:
        scoring_rule: The SignalCRPS used as the tilt loss (stored for the
            composition guard / future non-zero floors).
    """

    requires_proper_loss: bool = True

    def __init__(self, scoring_rule: ScoringRule) -> None:
        self.scoring_rule = scoring_rule

    def __call__(self, batch: SyntheticBatch) -> Tensor:
        """Return the zero signal floor for every dataset.

        Args:
            batch: SyntheticBatch (used only for batch size / device).

        Returns:
            Tensor of shape (B,) of zeros. No gradient.
        """
        B = batch.X.shape[0]
        return torch.zeros(B, dtype=torch.float32, device=batch.X.device)
```

Then in `make_baseline`, extend the proper-loss branch. Find:

```python
    if name in ("regret", "oracle"):
```

change it to:

```python
    if name in ("regret", "oracle", "signal_regret"):
```

and inside that branch, before `if name == "oracle":`, add:

```python
        if name == "signal_regret":
            return SignalRegretBaseline(loss_fn)
```

Also update the `make_baseline` docstring `name:` line to include `"signal_regret"`.

- [ ] **Step 4: Run to verify it passes**

Run: `conda run -n tabzz python -m pytest tests/test_signal_regret_baseline.py -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add src/tabzz/priors/baselines.py tests/test_signal_regret_baseline.py
git commit -m "feat(priors): SignalRegretBaseline (zero signal floor) + make_baseline wiring"
```

---

## Task 3: Register `"signal_crps"` in the loss factory

**Files:**
- Modify: `src/tabzz/losses/registry.py`
- Test: `tests/test_registry.py` (append)

- [ ] **Step 1: Write the failing test**

Append to `tests/test_registry.py`:

```python
def test_make_loss_signal_crps():
    from tabzz.losses.registry import make_loss
    from tabzz.losses.signal_crps import SignalCRPS
    loss = make_loss("signal_crps", num_quantiles=99)
    assert isinstance(loss, SignalCRPS)
    assert loss.num_quantiles == 99
    assert loss.is_strictly_proper is True
```

- [ ] **Step 2: Run to verify it fails**

Run: `conda run -n tabzz python -m pytest tests/test_registry.py::test_make_loss_signal_crps -v`
Expected: FAIL — `ValueError: Unknown loss 'signal_crps'`.

- [ ] **Step 3: Implement**

In `src/tabzz/losses/registry.py`, add the import:

```python
from tabzz.losses.signal_crps import SignalCRPS
```

and inside `make_loss`, before the final `raise`:

```python
    if name == "signal_crps":
        return SignalCRPS(**kwargs)
```

Update the docstring `name:` line to include `"signal_crps"`.

- [ ] **Step 4: Run to verify it passes**

Run: `conda run -n tabzz python -m pytest tests/test_registry.py -v`
Expected: PASS (all).

- [ ] **Step 5: Commit**

```bash
git add src/tabzz/losses/registry.py tests/test_registry.py
git commit -m "feat(losses): register 'signal_crps' in make_loss factory"
```

---

## Task 4: `signal_informativeness` diagnostic

**Files:**
- Create: `src/tabzz/eval/informativeness.py`
- Test: `tests/test_informativeness.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_informativeness.py`:

```python
import torch

from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.eval.informativeness import signal_informativeness


def _batch(X, f, train):
    B, T, _ = X.shape
    return SyntheticBatch(
        X=X, y=torch.zeros(B, T),
        d=torch.full((B,), X.shape[-1], dtype=torch.long),
        seq_lens=torch.full((B,), T, dtype=torch.long),
        train_sizes=torch.full((B,), train, dtype=torch.long),
        task="regression", f_signal=f,
    )


def test_learnable_signal_has_high_R2():
    torch.manual_seed(0)
    B, T = 2, 120
    X = torch.randn(B, T, 4)
    f = X[:, :, 0] + 0.5 * X[:, :, 1]          # signal is a function of X
    out = signal_informativeness(_batch(X, f, train=80))
    assert out.shape == (B,)
    assert (out > 0.5).all()


def test_pure_noise_signal_has_low_R2():
    torch.manual_seed(0)
    B, T = 2, 120
    X = torch.randn(B, T, 4)
    f = torch.randn(B, T)                       # signal independent of X
    out = signal_informativeness(_batch(X, f, train=80))
    # R² of an unlearnable target is near 0 or negative.
    assert (out < 0.3).all()
```

- [ ] **Step 2: Run to verify it fails**

Run: `conda run -n tabzz python -m pytest tests/test_informativeness.py -v`
Expected: FAIL — `ModuleNotFoundError: tabzz.eval.informativeness`.

- [ ] **Step 3: Implement**

Create `src/tabzz/eval/informativeness.py`:

```python
import numpy as np
import torch
from sklearn.ensemble import RandomForestRegressor
from torch import Tensor

from tabzz.interfaces.dataset import SyntheticBatch


def signal_informativeness(
    batch: SyntheticBatch, n_estimators: int = 50, seed: int = 0
) -> Tensor:
    """Per-dataset signal R²: how learnable the privileged f_τ is from X.

    A logged diagnostic (NOT a gate). Estimates I(D) = Var_x(E[f|x]) / Var_x(f)
    as the held-out R² of a RandomForest fit on (X_train, f_train) and scored on
    (X_test, f_test). Low I(D) on a dataset the tilt up-weights flags the
    causal-bias parking failure mode (signal present but not learnable from x).

    Args:
        batch: SyntheticBatch with privileged `f_signal`.
        n_estimators: Trees in the RandomForest.
        seed: RandomForest seed.

    Returns:
        Per-dataset R² of shape (B,); NaN where undefined (degenerate split).

    Raises:
        ValueError: If batch.f_signal is None.
    """
    if batch.f_signal is None:
        raise ValueError("signal_informativeness requires batch.f_signal")
    B = batch.X.shape[0]
    train_size = int(batch.train_sizes.min().item())
    out = torch.full((B,), float("nan"))
    for i in range(B):
        d = max(int(batch.d[i].item()), 1)
        X = batch.X[i, :, :d].detach().cpu().numpy()
        f = batch.f_signal[i].detach().cpu().numpy()
        X_tr, f_tr = X[:train_size], f[:train_size]
        X_te, f_te = X[train_size:], f[train_size:]
        if len(f_tr) < 2 or len(f_te) < 1 or float(np.std(f_te)) < 1e-8:
            continue
        rf = RandomForestRegressor(n_estimators=n_estimators, random_state=seed)
        rf.fit(X_tr, f_tr)
        pred = rf.predict(X_te)
        ss_res = float(((f_te - pred) ** 2).sum())
        ss_tot = float(((f_te - f_te.mean()) ** 2).sum())
        out[i] = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else float("nan")
    return out
```

- [ ] **Step 4: Run to verify it passes**

Run: `conda run -n tabzz python -m pytest tests/test_informativeness.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add src/tabzz/eval/informativeness.py tests/test_informativeness.py
git commit -m "feat(eval): signal_informativeness I(D) diagnostic (logged, not gated)"
```

---

## Task 5: Signal-regret integration through `TiltedPrior` (the payoff)

**Files:**
- Test: `tests/test_signal_regret_integration.py` (create)

This is the headline verification: signal regret yields **graded, positive** excess on the synthetic prior (where GBDT-regret was degenerate), with `TiltedPrior` unmodified.

- [ ] **Step 1: Write the failing test**

Create `tests/test_signal_regret_integration.py`:

```python
import torch

from tabzz.config.base import ModelConfig, PriorConfig, LearnableHPConfig
from tabzz.adapters.tabicl_model import TabICLModel
from tabzz.priors.learnable_hp_prior import LearnableHPPrior
from tabzz.priors.tilted_prior import TiltedPrior
from tabzz.losses.signal_crps import SignalCRPS
from tabzz.priors.baselines import SignalRegretBaseline


def _build(seq_len=48, m=99):
    mcfg = ModelConfig.tiny()
    mcfg.task = "regression"
    mcfg.num_quantiles = m
    mcfg.decoupled_head = True
    model = TabICLModel(mcfg, device="cpu")
    prior = LearnableHPPrior(
        cfg=LearnableHPConfig(),
        prior_cfg=PriorConfig(
            task="regression", batch_size=4, max_seq_len=seq_len,
            min_features=4, max_features=6,
            privileged=True, privileged_mc_samples=4,
        ),
        device="cpu",
    )
    loss = SignalCRPS(num_quantiles=m)
    baseline = SignalRegretBaseline(loss)
    return model, prior, loss, baseline


def test_tilted_prior_accepts_signal_pair():
    # The requires_proper_loss guard must accept (SignalCRPS, SignalRegretBaseline).
    model, prior, loss, baseline = _build()
    tilted = TiltedPrior(prior, model, baseline, loss, beta=1.0)
    assert tilted.beta == 1.0


def test_signal_regret_is_graded_and_positive():
    # The payoff: an untrained model has POSITIVE, NON-UNIFORM signal regret on the
    # synthetic prior — unlike GBDT-regret, which was 0/uniform there.
    model, prior, loss, baseline = _build()
    tilted = TiltedPrior(prior, model, baseline, loss, beta=1.0)
    g = torch.Generator().manual_seed(0)
    wb = tilted.sample(4, generator=g)
    assert wb.excess.shape == (4,)
    assert torch.isfinite(wb.excess).all()
    assert (wb.excess >= 0).all()
    assert wb.excess.max() > 0.0            # signal regret has signal
    assert wb.excess.std() > 1e-4           # graded across datasets (not degenerate)
    assert torch.allclose(wb.weights.sum(), torch.tensor(1.0), atol=1e-5)
```

- [ ] **Step 2: Run to verify it fails or passes**

Run: `conda run -n tabzz python -m pytest tests/test_signal_regret_integration.py -v`
Expected: PASS — all building blocks exist (Plans 1+2 + Tasks 1-2). If `test_signal_regret_is_graded_and_positive` FAILS with `excess.std() ≈ 0` or `excess.max() == 0`, that is a real signal — investigate (it would mean the signal head is degenerate or `f_signal` is constant), do NOT weaken the assertion. If it fails because `TiltedPrior.__init__` raised on the proper-loss guard, `SignalCRPS.is_strictly_proper`/`ScoringRule` conformance is wrong — fix that in Task 1's module.

- [ ] **Step 3: No new implementation expected**

This is an integration guard over Tasks 1-2 + Plans 1-2. If it fails, fix the implicated module (Task 1 or 2), not the test.

- [ ] **Step 4: Run the module**

Run: `conda run -n tabzz python -m pytest tests/test_signal_regret_integration.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add tests/test_signal_regret_integration.py
git commit -m "test(decoupled): signal regret is graded+positive on the synthetic prior"
```

---

## Task 6: AlternatingScheme saddle step on the signal channel

**Files:**
- Test: `tests/test_signal_regret_integration.py` (append)

Proves the full from-scratch saddle loop runs on the decoupled signal channel: θ-step trains with `DecoupledLoss`, the tilt uses signal regret, φ updates via REINFORCE with `stop_grad=True`.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_signal_regret_integration.py`:

```python
def test_alternating_scheme_signal_regret_step_runs():
    from tabzz.config.base import TiltConfig
    from tabzz.losses.decoupled import DecoupledLoss
    from tabzz.training.scheme import AlternatingScheme

    model, prior, sig_loss, baseline = _build(seq_len=48, m=99)
    tilted = TiltedPrior(prior, model, baseline, sig_loss, beta=1.0)
    theta_opt = torch.optim.AdamW(model.trainable_parameters(), lr=1e-3)
    phi_opt = torch.optim.SGD(prior.parameters(), lr=1e-2)
    tilt_cfg = TiltConfig(
        beta=1.0, beta_mode="ess", ess_target_frac=0.5,
        stop_grad=True, reference_refresh_every=1, phi_steps_per_theta_step=1,
    )
    # theta-step trains the FULL decoupled loss; the tilt (inside `tilted`) uses signal regret.
    train_loss = DecoupledLoss(num_quantiles=99, num_conv_samples=8)
    scheme = AlternatingScheme(
        model, tilted, train_loss, theta_opt, tilt_cfg,
        grad_clip=1.0, phi_optimizer=phi_opt, guard_cfg=LearnableHPConfig(),
    )
    g = torch.Generator().manual_seed(0)
    metrics = None
    for _ in range(2):
        metrics = scheme.step(g)
    assert torch.isfinite(torch.tensor(metrics["loss"]))
    assert metrics["mean_excess"] > 0.0          # signal regret is live
    assert 0.0 < metrics["ess_frac"] <= 1.0
    assert metrics["beta"] >= 0.0
```

- [ ] **Step 2: Run to verify it fails or passes**

Run: `conda run -n tabzz python -m pytest tests/test_signal_regret_integration.py::test_alternating_scheme_signal_regret_step_runs -v`
Expected: PASS. If it ERRORS inside the θ-step because `DecoupledLoss` can't find `f_signal` on the batch, confirm the prior is `privileged=True` (it is, via `_build`) and that `AlternatingScheme` passes the same batch to the θ-loss (it does — `theta_batch` is the tilt batch). If it ERRORS in the φ-step, confirm `stop_grad=True` (the v1 constraint) so φ reuses the cached signal-regret excess. Do NOT modify `AlternatingScheme` — if a change there seems required, STOP and report (it would mean the φ-consistency constraint needs the deferred `tilt_loss_fn`).

- [ ] **Step 3: No new implementation expected**

Integration guard. Any failure points at a Task 1/2 module or a misconfigured `TiltConfig`, not at `AlternatingScheme`/`TiltedPrior`.

- [ ] **Step 4: Run the module**

Run: `conda run -n tabzz python -m pytest tests/test_signal_regret_integration.py -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add tests/test_signal_regret_integration.py
git commit -m "test(decoupled): AlternatingScheme saddle step on signal channel (stop_grad+REINFORCE)"
```

---

## Task 7: Runnable signal-regret gate experiment

**Files:**
- Create: `experiments/local/signal_regret_gate.py`

A thin, line-buffered demonstration for manual GPU runs that prints per-step `excess` / `ess_frac` / mean `I(D)`, mirroring `experiments/local/l3_saddle_gate.py`'s logging style.

- [ ] **Step 1: Create the script**

Create `experiments/local/signal_regret_gate.py`:

```python
"""Signal-regret gate — does decoupled signal regret give a non-degenerate tilt?

From-scratch decoupled model + privileged prior + signal-regret tilt. Unlike the
GBDT-regret gate (degenerate on the synthetic prior: excess≈0, ESS≈1), signal
regret scores the model's signal head against the true f_τ, so it stays graded
and positive. Reports per-step excess / ESS / mean informativeness I(D).

Run:
    conda run -n tabzz python -m experiments.local.signal_regret_gate --device cuda --steps 30
"""
import argparse
import sys
import time

import torch

from tabzz.config.base import ModelConfig, PriorConfig, LearnableHPConfig, TiltConfig
from tabzz.adapters.tabicl_model import TabICLModel
from tabzz.priors.learnable_hp_prior import LearnableHPPrior
from tabzz.priors.tilted_prior import TiltedPrior
from tabzz.losses.signal_crps import SignalCRPS
from tabzz.losses.decoupled import DecoupledLoss
from tabzz.priors.baselines import SignalRegretBaseline
from tabzz.eval.informativeness import signal_informativeness
from tabzz.training.scheme import AlternatingScheme
from tabzz.utils.seed import set_seed

_T0 = time.perf_counter()


def log(msg=""):
    print(f"[t+{time.perf_counter() - _T0:6.1f}s] {msg}", flush=True)


def main():
    p = argparse.ArgumentParser(description="Decoupled signal-regret gate")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--num-quantiles", type=int, default=99)
    p.add_argument("--mc-samples", type=int, default=16)
    p.add_argument("--max-seconds", type=float, default=900.0)
    args = p.parse_args()
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    set_seed(args.seed)

    mcfg = ModelConfig.tiny()
    mcfg.task = "regression"
    mcfg.num_quantiles = args.num_quantiles
    mcfg.decoupled_head = True
    model = TabICLModel(mcfg, device=args.device)

    prior = LearnableHPPrior(
        cfg=LearnableHPConfig(),
        prior_cfg=PriorConfig(
            task="regression", batch_size=8, max_seq_len=args.seq_len,
            privileged=True, privileged_mc_samples=args.mc_samples,
        ),
        device=args.device,
    )
    sig_loss = SignalCRPS(num_quantiles=args.num_quantiles)
    baseline = SignalRegretBaseline(sig_loss)
    tilted = TiltedPrior(prior, model, baseline, sig_loss, beta=1.0)
    train_loss = DecoupledLoss(num_quantiles=args.num_quantiles)

    theta_opt = torch.optim.AdamW(model.trainable_parameters(), lr=1e-3)
    phi_opt = torch.optim.SGD(prior.parameters(), lr=1e-2)
    tilt_cfg = TiltConfig(
        beta=1.0, beta_mode="ess", ess_target_frac=0.5,
        stop_grad=True, reference_refresh_every=1,
    )
    scheme = AlternatingScheme(
        model, tilted, train_loss, theta_opt, tilt_cfg,
        grad_clip=1.0, phi_optimizer=phi_opt, guard_cfg=LearnableHPConfig(),
    )

    print("=" * 64)
    print("Decoupled signal-regret gate (from scratch)")
    print(f"seq_len={args.seq_len} steps={args.steps} m={args.num_quantiles} device={args.device}")
    print("=" * 64)

    g = torch.Generator().manual_seed(args.seed)
    for s in range(args.steps):
        m = scheme.step(g)
        if s % 5 == 0 or s == args.steps - 1:
            iod = signal_informativeness(prior.sample(prior.batch_size, generator=g))
            iod_mean = float(iod[~torch.isnan(iod)].mean()) if (~torch.isnan(iod)).any() else float("nan")
            log(f"step {s+1}/{args.steps}  loss={m['loss']:.4f}  excess={m['mean_excess']:.4f}  "
                f"beta={m['beta']:.2f}  ess={m['ess_frac']:.3f}  I(D)~{iod_mean:.3f}")
        if time.perf_counter() - _T0 > args.max_seconds:
            log("*** ABORTED — over budget ***"); sys.exit(2)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Smoke-run it (bounded, CPU)**

Run: `conda run -n tabzz python -m experiments.local.signal_regret_gate --device cpu --seq-len 48 --steps 2 --num-quantiles 99 --mc-samples 4 --max-seconds 300`
Expected: prints a banner and at least one `step` line with `excess>0` and `0<ess<=1`, exits 0. (This is a manual smoke check, not a pytest test.)

- [ ] **Step 3: Commit**

```bash
git add experiments/local/signal_regret_gate.py
git commit -m "feat(experiments): runnable decoupled signal-regret gate"
```

---

## Task 8: Full-suite regression check

**Files:** none (verification only)

- [ ] **Step 1: Run the entire suite**

Run: `conda run -n tabzz python -m pytest tests/ -q`
Expected: all pre-existing tests plus the new ones PASS. Everything added is opt-in (new loss/baseline names, new modules), so existing behavior is unchanged.

- [ ] **Step 2: If anything fails, fix before continuing**

Likely-only risk: an import cycle (`baselines.py` ↔ `signal_crps.py` ↔ `decoupled.py`). `signal_crps.py` imports `split_decoupled` from `decoupled.py`; `baselines.py` imports nothing from `signal_crps` at module top (it only type-hints `ScoringRule`). Confirm: `conda run -n tabzz python -c "from tabzz.priors.baselines import SignalRegretBaseline; from tabzz.losses.signal_crps import SignalCRPS; print('ok')"`.

- [ ] **Step 3: Commit (only if a fix was needed)**

```bash
git add -A
git commit -m "fix: reconcile signal-regret modules with existing imports"
```

---

## Self-Review (completed by plan author)

**Spec coverage (Plan 3 slice):**
- Dedicated `SignalRegretBaseline`, `TiltedPrior` untouched (§4) → Task 2; `SignalCRPS` as the tilt loss (§4) → Task 1; configuration-only wiring verified by Task 5.
- `excess = signal regret` via `ℓ★ = 0` (§3 accept-bias) → Task 2 (zeros) + Task 5 (graded/positive excess).
- `I(D)` logged, not gated (§7) → Task 4 + used for logging in Task 7.
- φ-consistency constraint: v1 = `stop_grad=True` + REINFORCE (§6) → Task 6 (explicit `TiltConfig(stop_grad=True)`; no `AlternatingScheme` edits).
- The payoff (non-degenerate SNIS on the synthetic prior where GBDT-regret was degenerate) → Task 5 (`excess.max()>0`, `excess.std()>0`) + Task 7 (runnable gate).
- D1×D2 propriety: `SignalCRPS.is_strictly_proper=True`, conforms to `ScoringRule`, passes `TiltedPrior`'s guard → Task 1 + Task 5 (`test_tilted_prior_accepts_signal_pair`).
- Invariants (no tabicl import in these files; `(B,)` unreduced; `train_sizes.min()`; no `third_party/`/`TiltedPrior`/`AlternatingScheme` edits) honored across tasks.

**Deferred (out of Plan 3):** reparam/two-timescale signal regret (needs `AlternatingScheme.tilt_loss_fn`); Rao-Blackwell causal floor (SignalRegretBaseline stays zeros); Tree-SCM privileged labels (Plan 1 follow-up); real-data eval.

**Placeholder scan:** none — every step has runnable code/commands and expected output.

**Type consistency:** `SignalCRPS(num_quantiles)` `__call__ -> (B,)`; `SignalRegretBaseline(scoring_rule)` `__call__(batch) -> (B,)` zeros, `requires_proper_loss=True`; `make_baseline("signal_regret", loss_fn)`; `make_loss("signal_crps", ...)`; `signal_informativeness(batch) -> (B,)` — names/signatures identical across Tasks 1-7 and match the existing `Baseline`/`ScoringRule`/`Loss` contracts.
