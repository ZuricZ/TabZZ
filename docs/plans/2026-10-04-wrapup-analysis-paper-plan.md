# Wrap-up Analysis Paper Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the three experiments that close out the regret-tilt line (E1 real corpus with 5 seeds;
E2 synthetic oracle tilt with a running normalizer; E3 RTFM-style settings-level unanchored tilt,
with a GBDT-reward arm and an oracle-reward arm), then rewrite the paper as an analysis paper.

**Architecture:**
- **E2 needs a new weighting mode** in `TiltedPrior`: `beta_mode="running"`. It uses a fixed β,
  calibrated on an independent pool of datasets, a log-space EMA normalizer Ẑ, an optional
  weight cap and a PSIS Pareto-k̂ diagnostic. The math lives in a new module,
  `priors/running_tilt.py`.
- **E3 reuses** the existing `FamilyMixturePrior` and `FamilyMixtureAdversary` (exponential weights
  over families, ESS-constrained, uniform base), over new **cell priors**: `TabICLPrior` restricted
  by an HP filter and a fixed mlp/tree choice.
- **E3a also needs a new best-of-GBDTs reference**, `regret_best`.
- **E1 needs no code:** it reruns the existing corpus configs at seeds 3 and 4 through
  `g2_sweep.py`.

**Tech Stack:** Python 3.13, PyTorch 2.10, numpy, scipy (`genpareto`), pandas, CatBoost/sklearn
(GBDT references), the `g2_sweep.py` driver, LaTeX.

**Spec:** `docs/design/2026-10-04-wrapup-analysis-paper-design.md`. Background for the normalizer:
`docs/design/2026-09-28-tilt-normalizer-decision.md`.

## Global Constraints

- Never edit anything under `third_party/`. Only `src/tabzz/adapters/` may import `tabicl`.
- `Loss.__call__` returns unreduced `(B,)`. Reduction happens in the scheme.
- Python 3.13 type syntax (`X | Y`, `list[X]`). Never `from __future__ import annotations`.
  Google-style docstrings. Comments only where the reason is non-obvious.
- Tests are CPU-only and cheap. GPU checks are one-off probes, not tests. Real integration tests are
  `@pytest.mark.slow`. Run the tests with
  `conda run -n tabzz python -m pytest tests/ -q` (fast) and `-m ''` (full) before the box runs.
- Commits never mention Claude: no `Co-Authored-By` lines.
- Nothing under `docs/` is deleted. Superseded docs only get their status row changed in
  `docs/README.md`.
- Ask the user before pushing, merging or deleting branches.
- Rented box: the A30 (24 GB). Its IP changes on every unpause; the user sends it. Use key
  `~/.ssh/gpu_cloud` and keep files under `/home`. When `pkill` or `pgrep` runs over SSH, use a
  pattern that cannot match the SSH command line itself (wrap a character in brackets, e.g.
  `[r]un_experiment`).
- Paired design: each tilt seed must draw exactly the same batch stream as the uniform seed with
  the same number.
- Evaluation: the 17 BeyondArena IID tasks of at most 10k rows, task-level paired stats, G1 =
  0.3470.

## Review Focus

1. **Calibration must not consume the training generator.** Otherwise the tilt arm's batch stream
   diverges from the uniform arm's. Pinned by `test_running_mode_keeps_batch_stream_identical`
   (Task 3).
2. **Large β·g must not overflow** (float32 `exp` overflows above 88). The normalizer works in log
   space. Pinned by `test_normalizer_no_overflow_large_beta_g` (Task 2).
3. **Resuming a running-mode run must restore β and Ẑ,** not recalibrate. Pinned by
   `test_running_state_roundtrip` (Task 3).
4. **A cell whose HP filter rejects everything must fail loudly,** not loop forever. Pinned by
   `test_cell_prior_impossible_filter_raises` (Task 5).
5. **Best-of-baselines with an invalid component:** the minimum is taken over valid references only,
   and a dataset is valid if any reference is valid. Pinned by
   `test_best_of_ignores_invalid_component` (Task 4).

---

## File map

| File | Change | Responsibility |
|---|---|---|
| `paper/archive/2026-10-04-v1/` | create | frozen copy of the current draft |
| `src/tabzz/priors/running_tilt.py` | create | `RunningNormalizer`, `calibrate_beta`, `pareto_khat` |
| `src/tabzz/priors/tilt.py` | modify | `ess_fraction` normalizes its input |
| `src/tabzz/priors/tilted_prior.py` | modify | `beta_mode="running"`, independent calibration, `diag`, state |
| `src/tabzz/config/base.py` | modify | `SchemeConfig`: `"running"` mode, `running_window`, `weight_cap`, `calib_batches`, `calib_seed` |
| `src/tabzz/training/scheme/unified.py` | modify | pass running args; diag metrics; `tilt` in state_dict |
| `src/tabzz/priors/baselines/best_of.py` | create | `BestOfBaseline` (min over references) |
| `src/tabzz/priors/baselines/factory.py` | modify | `"regret_best"` |
| `src/tabzz/adapters/tabicl_prior.py` | modify | optional `hp_filter`, `mix_probas` |
| `src/tabzz/priors/cells.py` | create | cell definitions, bin edges, `make_cell_priors` |
| `experiments/paper1/run_experiment.py` | modify | `prior="cells"` builds a `FamilyMixturePrior` |
| `experiments/paper1/configs.py` | modify | new kwargs and E2/E3 configs; uniform synthetic seeds 0–4 |
| `experiments/paper1/compare_arms.py` | create | paired tilt − uniform stats from sweep CSVs |
| `tests/test_running_tilt.py`, `tests/test_best_of_baseline.py`, `tests/test_cells.py`, `tests/test_compare_arms.py` | create | unit tests |
| `tests/test_tilted_prior.py`, `tests/test_unified_scheme.py`, `tests/test_experiment_configs.py` | modify | running-mode and config tests |
| `docs/reports/2026-10-xx-wrapup-results.md` | create | E1–E3 results |
| `paper/adversarial-post-training.tex` | rewrite | analysis paper |

---

### Task 1: Preserve the current paper

**Files:**
- Create: `paper/archive/2026-10-04-v1/` (copies)
- Modify: `docs/README.md` (one line under "Other places that hold docs")

- [ ] **Step 1: Copy the draft, PDF and figures**

```bash
cd "/c/D/Side Projects/TabZZ"
mkdir -p paper/archive/2026-10-04-v1
cp paper/adversarial-post-training.tex paper/adversarial-post-training.pdf paper/archive/2026-10-04-v1/
cp -r paper/figs paper/archive/2026-10-04-v1/figs
ls paper/archive/2026-10-04-v1
```
Expected: `adversarial-post-training.pdf  adversarial-post-training.tex  figs`

- [ ] **Step 2: Note the archive in the docs index**

In `docs/README.md`, under "Other places that hold docs:", add:
```markdown
- `paper/archive/2026-10-04-v1/` is the pre-wrap-up draft (method/theory paper, no experiments), frozen before the analysis-paper rewrite.
```
`docs/README.md` holds the user's uncommitted edits. Stage only this hunk with
`git add -p docs/README.md`. If interactive staging is unavailable, leave README uncommitted and
tell the user.

- [ ] **Step 3: Commit and tag**

```bash
git add paper/archive/2026-10-04-v1
git commit -m "docs(paper): archive the pre-wrap-up draft (v1)"
git tag paper-v1-pre-wrapup
```
The tag is local only. Do not push it without asking.

---

### Task 2: Running normalizer: math module

**Files:**
- Create: `src/tabzz/priors/running_tilt.py`
- Modify: `src/tabzz/priors/tilt.py` (`ess_fraction`)
- Test: `tests/test_running_tilt.py`

**Interfaces:**
- Produces:
  - `RunningNormalizer(beta: float, log_z: float, window: int = 64, cap: float = 0.0, khat_window: int = 1024)`
  - `.weights(g: Tensor) -> Tensor` returns (B,) float32 weights averaging about 1/B.
  - `.beta`, `.log_z`, `.last_cap_frac`, `.khat() -> float`, `.state_dict() -> dict`,
    `.load_state_dict(dict)`
  - `calibrate_beta(g_pool: Tensor, ess_target_frac: float, beta_max: float = 1e4) -> tuple[float, float]`
    returns `(beta, log_z)`.
  - `pareto_khat(log_w: Tensor) -> float`.
  - `ess_fraction(weights)` now accepts unnormalized weights.

- [ ] **Step 1: Write the failing tests**

```python
"""Tests for the running-normalizer tilt and the Pareto-k̂ diagnostic."""

import math

import numpy as np
import pytest
import torch

from tabzz.priors.running_tilt import RunningNormalizer, calibrate_beta, pareto_khat
from tabzz.priors.tilt import ess_fraction


def test_weights_average_one_over_b_at_stationarity():
    g = torch.tensor([0.0, 0.1, 0.2, 0.3])
    beta = 2.0
    log_z = float(torch.logsumexp(beta * g, 0) - math.log(4))
    n = RunningNormalizer(beta, log_z, window=8)
    w = n.weights(g)
    assert w.shape == (4,)
    assert float(w.sum()) == pytest.approx(1.0, rel=1e-5)
    assert float(w[3] / w[0]) == pytest.approx(math.exp(beta * 0.3), rel=1e-5)


def test_ema_tracks_shift_in_reward_level():
    n = RunningNormalizer(beta=1.0, log_z=0.0, window=4)
    for _ in range(100):
        n.weights(torch.full((8,), 2.0))
    assert n.log_z == pytest.approx(2.0, abs=1e-3)


def test_window_one_uses_current_batch_only():
    n = RunningNormalizer(beta=1.0, log_z=-5.0, window=1)
    w = n.weights(torch.tensor([0.0, 1.0]))
    assert float(w.sum()) == pytest.approx(1.0, rel=1e-6)


def test_normalizer_no_overflow_large_beta_g():
    n = RunningNormalizer(beta=500.0, log_z=0.0, window=16)
    w = n.weights(torch.tensor([0.0, 0.5, 1.0]))
    assert torch.isfinite(w).all()
    assert float(w.max()) > 0


def test_cap_limits_weight_and_reports_rate():
    n = RunningNormalizer(beta=10.0, log_z=0.0, window=1000, cap=2.0)
    w = n.weights(torch.tensor([0.0, 0.0, 0.0, 3.0]))
    assert float(w.max()) <= 2.0 / 4 + 1e-7
    assert n.last_cap_frac == pytest.approx(0.25)


def test_state_dict_roundtrip():
    n = RunningNormalizer(beta=3.0, log_z=0.7, window=5, cap=4.0)
    n.weights(torch.tensor([0.1, 0.2]))
    m = RunningNormalizer(beta=0.0, log_z=0.0)
    m.load_state_dict(n.state_dict())
    g = torch.tensor([0.3, 0.0])
    assert torch.allclose(n.weights(g), m.weights(g))


def test_calibrate_beta_hits_ess_target():
    g = torch.rand(1024, generator=torch.Generator().manual_seed(0))
    beta, log_z = calibrate_beta(g, ess_target_frac=0.5)
    w = torch.softmax(beta * g, 0)
    assert ess_fraction(w) == pytest.approx(0.5, abs=0.02)
    assert log_z == pytest.approx(float(torch.logsumexp(beta * g, 0) - math.log(1024)))


def test_calibrate_beta_constant_pool_is_uniform():
    beta, log_z = calibrate_beta(torch.zeros(64), ess_target_frac=0.5)
    assert beta == 0.0
    assert log_z == pytest.approx(0.0)


def test_ess_fraction_accepts_unnormalized_weights():
    w = torch.tensor([1.0, 1.0, 2.0])
    assert ess_fraction(w) == pytest.approx(ess_fraction(w / w.sum()))


def test_pareto_khat_heavy_tail():
    rng = np.random.default_rng(0)
    w = rng.pareto(2.0, size=4000) + 1.0  # GPD tail shape 1/2
    assert 0.3 < pareto_khat(torch.tensor(np.log(w))) < 0.75


def test_pareto_khat_light_tail():
    rng = np.random.default_rng(1)
    lw = rng.normal(0.0, 0.1, size=4000)
    assert pareto_khat(torch.tensor(lw)) < 0.3


def test_pareto_khat_too_few_is_nan():
    assert math.isnan(pareto_khat(torch.zeros(10)))
```

- [ ] **Step 2: Run them to confirm they fail**

Run: `conda run -n tabzz python -m pytest tests/test_running_tilt.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'tabzz.priors.running_tilt'`

- [ ] **Step 3: Implement**

`src/tabzz/priors/running_tilt.py`:
```python
"""Running-normalizer tilt weights and the PSIS Pareto-k̂ diagnostic.

Implements docs/design/2026-09-28-tilt-normalizer-decision.md: instead of normalizing
exp(βg) inside each batch (per-batch SNIS caps any up-weight at ×B and re-solves β every
step), β is fixed once and the normalizer Ẑ is a moving average of the batch mean of
exp(βg). Weights are w_i = exp(βg_i) / (B·Ẑ), so they average 1/B and the scheme's
weighted sum stays on the scale of a plain mean.
"""

import math
from collections import deque

import numpy as np
import torch
from torch import Tensor

from tabzz.priors.tilt import solve_beta_for_ess


class RunningNormalizer:
    """Fixed-β tilt weights with an EMA normalizer kept in log space.

    Args:
        beta: Fixed inverse temperature.
        log_z: Initial log Ẑ (from the calibration pool).
        window: EMA horizon in batches; the newest batch mean gets weight 1/window.
        cap: Cap each weight at ``cap``/B, i.e. ``cap`` times the uniform weight (0 = off).
        khat_window: Number of recent log-weights kept for :meth:`khat`.

    Raises:
        ValueError: If ``window`` < 1 or ``cap`` < 0.
    """

    def __init__(
        self,
        beta: float,
        log_z: float,
        window: int = 64,
        cap: float = 0.0,
        khat_window: int = 1024,
    ) -> None:
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        if cap < 0:
            raise ValueError(f"cap must be >= 0, got {cap}")
        self.beta = float(beta)
        self.log_z = float(log_z)
        self.window = int(window)
        self.cap = float(cap)
        self.recent: deque[float] = deque(maxlen=khat_window)
        self.last_cap_frac = 0.0

    def weights(self, g: Tensor) -> Tensor:
        """Update Ẑ with this batch, then return its weights.

        Args:
            g: (B,) rewards (0 for invalid datasets), no gradient needed.

        Returns:
            (B,) float32 weights, no gradient, averaging about 1/B over batches.
        """
        lu = self.beta * g.detach().double().cpu()
        b = lu.numel()
        log_m = float(torch.logsumexp(lu, 0)) - math.log(b)
        if self.window == 1:
            self.log_z = log_m
        else:
            a = 1.0 / self.window
            self.log_z = float(
                np.logaddexp(math.log1p(-a) + self.log_z, math.log(a) + log_m)
            )
        w = torch.exp(lu - self.log_z) / b
        if self.cap > 0:
            capped = w > self.cap / b
            self.last_cap_frac = float(capped.double().mean())
            w = torch.where(capped, torch.full_like(w, self.cap / b), w)
        self.recent.extend(lu.tolist())
        return w.float()

    def khat(self) -> float:
        """Pareto-k̂ of the recent log-weights (see :func:`pareto_khat`)."""
        return pareto_khat(torch.tensor(list(self.recent), dtype=torch.float64))

    def state_dict(self) -> dict:
        """β, log Ẑ, settings and the k̂ window."""
        return {
            "beta": self.beta, "log_z": self.log_z, "window": self.window, "cap": self.cap,
            "recent": list(self.recent), "khat_window": self.recent.maxlen,
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore :meth:`state_dict` output.

        Args:
            state: Output of :meth:`state_dict`.
        """
        self.beta = float(state["beta"])
        self.log_z = float(state["log_z"])
        self.window = int(state["window"])
        self.cap = float(state["cap"])
        self.recent = deque(state["recent"], maxlen=state["khat_window"])


def calibrate_beta(
    g_pool: Tensor, ess_target_frac: float, beta_max: float = 1e4
) -> tuple[float, float]:
    """Fixed β for a pool of rewards, and the matching initial log Ẑ.

    Args:
        g_pool: (N,) rewards of the calibration pool.
        ess_target_frac: Target ESS / N of the pool's softmax weights.
        beta_max: Cap for the β solver.

    Returns:
        (β, log Ẑ₀) with Ẑ₀ the pool mean of exp(βg).
    """
    g = g_pool.detach().double()
    beta = solve_beta_for_ess(g, ess_target_frac, beta_max=beta_max)
    log_z = float(torch.logsumexp(beta * g, 0)) - math.log(g.numel())
    return float(beta), log_z


def pareto_khat(log_w: Tensor) -> float:
    """PSIS Pareto shape k̂ of importance weights (Vehtari et al., 2024).

    Fits a generalized Pareto distribution to the exceedances of the M = min(0.2·S, 3·√S)
    largest weights over the next-largest one. k̂ < 0.7 means the weights' tail is light
    enough for reliable estimates; k̂ > 0.7 means the tilt asks for more than the prior covers.

    Args:
        log_w: (S,) log importance weights.

    Returns:
        k̂, NaN for fewer than 20 weights, 0.0 for a flat tail.
    """
    from scipy.stats import genpareto

    lw = np.sort(np.asarray(log_w, dtype=np.float64))
    s = lw.size
    m = int(min(0.2 * s, 3 * math.sqrt(s)))
    if s < 20 or m < 5:
        return float("nan")
    w = np.exp(lw - lw[-1])
    exc = w[-m:] - w[-m - 1]
    if not np.any(exc > 0):
        return 0.0
    k, _, _ = genpareto.fit(exc, floc=0)
    return float(k)
```

In `src/tabzz/priors/tilt.py`, replace the body of `ess_fraction`, keeping its docstring and
changing "summing to 1" to "(any positive scale)":
```python
    w = weights.detach().float()
    w = w / w.sum()
    return float(1.0 / (w**2).sum().item()) / w.numel()
```

- [ ] **Step 4: Run the tests**

Run: `conda run -n tabzz python -m pytest tests/test_running_tilt.py tests/test_tilt.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/tabzz/priors/running_tilt.py src/tabzz/priors/tilt.py tests/test_running_tilt.py
git commit -m "feat(tilt): running-normalizer weights, fixed-beta calibration, Pareto-k diagnostic"
```

---

### Task 3: Running mode in TiltedPrior and the scheme

**Files:**
- Modify: `src/tabzz/config/base.py` (`SchemeConfig`)
- Modify: `src/tabzz/priors/tilted_prior.py`
- Modify: `src/tabzz/training/scheme/unified.py`
- Test: `tests/test_tilted_prior.py`, `tests/test_unified_scheme.py`

**Interfaces:**
- Consumes: `RunningNormalizer`, `calibrate_beta` (Task 2).
- Produces:
  - `SchemeConfig.beta_mode` accepts `"running"`. New fields: `running_window: int = 64`,
    `weight_cap: float = 0.0`, `calib_batches: int = 64`, `calib_seed: int = 9_999`.
  - `TiltedPrior(..., running_window=64, weight_cap=0.0, calib_batches=64, calib_seed=9_999)`.
  - `TiltedPrior.state_dict()` and `load_state_dict()`.
  - `WeightedBatch.diag: dict`, with keys `log_z`, `cap_frac` and `khat` in running mode.
  - The scheme's metrics include `**wb.diag`. The scheme's `state_dict()` has a `"tilt"` key.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_unified_scheme.py`:
```python
def test_running_mode_weights_not_batch_normalized():
    s = _scheme(beta_mode="running", calib_batches=4, running_window=8)
    m = s.step(torch.Generator().manual_seed(0))
    for k in ("log_z", "cap_frac", "khat"):
        assert k in m
    assert m["beta"] > 0
    assert float(s._last.weights.sum()) != pytest.approx(1.0, abs=1e-9)


def test_running_mode_keeps_batch_stream_identical():
    """Calibration draws from its own generator: tilt and uniform arms see the same batches."""
    p_tilt, p_uni = RegressionMockPrior(batch_size=4), RegressionMockPrior(batch_size=4)
    s_tilt = _scheme(prior=p_tilt, beta_mode="running", calib_batches=3)
    s_uni = _scheme(adversary_cls=NoAdversary, prior=p_uni)
    g1, g2 = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
    for _ in range(3):
        s_tilt.step(g1)
        s_uni.step(g2)
    assert torch.equal(s_tilt._last.batch.y, s_uni._last.batch.y)


def test_running_state_roundtrip():
    s = _scheme(beta_mode="running", calib_batches=2, reward_refresh_every=1)
    s.step(torch.Generator().manual_seed(0))
    state = s.state_dict()
    t = _scheme(beta_mode="running", calib_batches=2, reward_refresh_every=1)
    t.load_state_dict(state)
    n_s, n_t = s.tilted._normalizer, t.tilted._normalizer
    assert n_t is not None and n_t.beta == n_s.beta and n_t.log_z == n_s.log_z
```

Check first whether `RegressionMockPrior` exposes a `calls` counter and whether its batches depend
only on the generator; `test_each_batch_trains_exactly_once` already uses `prior.calls`. The
calibration draws use their own generator, so `p_tilt.calls` is higher than `p_uni.calls`; the test
compares batch content, not call counts.

Append to `tests/test_tilted_prior.py`:
```python
def test_scheme_config_accepts_running_mode():
    from tabzz.config.base import SchemeConfig

    cfg = SchemeConfig(beta_mode="running", running_window=16, weight_cap=5.0)
    assert cfg.beta_mode == "running"
    with pytest.raises(ValueError):
        SchemeConfig(beta_mode="running", running_window=0)
```

- [ ] **Step 2: Run them to confirm they fail**

Run: `conda run -n tabzz python -m pytest tests/test_unified_scheme.py tests/test_tilted_prior.py -q -k "running"`
Expected: FAIL. `SchemeConfig` rejects `beta_mode='running'`, or `TypeError` on the unknown fields.

- [ ] **Step 3: Implement**

`src/tabzz/config/base.py`, `SchemeConfig`:
- Add the new fields after `beta_max`, and document them in the class docstring:
```python
    running_window: int = 64
    weight_cap: float = 0.0
    calib_batches: int = 64
    calib_seed: int = 9_999
```
- Docstring lines:
  `running_window: beta_mode="running" — EMA horizon (batches) of the normalizer Ẑ.`
  `weight_cap: beta_mode="running" — cap weights at this multiple of uniform (0 = off).`
  `calib_batches: beta_mode="running" — batches scored once to fix β (ESS target on the pool).`
  `calib_seed: beta_mode="running" — seed of the calibration draws (independent of the training stream).`
- In `__post_init__`, set `"beta_mode": ("ess", "fixed", "running")` and add:
```python
        if self.running_window < 1:
            raise ValueError("running_window must be >= 1")
        if self.calib_batches < 1:
            raise ValueError("calib_batches must be >= 1")
```

`src/tabzz/priors/tilted_prior.py`:
- Add `diag: dict = field(default_factory=dict)` to `WeightedBatch`, documented as
  `diag: Weighting diagnostics (running mode: log_z, cap_frac, khat).`
- Add the keyword-only arguments `running_window: int = 64, weight_cap: float = 0.0,
  calib_batches: int = 64, calib_seed: int = 9_999` to `__init__`. Store them, set
  `self._normalizer = None`, and document them in Args.
- Factor the scoring block of `sample` (cross-fit split, eval-mode reward call, restoring the training
  flag) into:
```python
    def _score(self, batch: SyntheticBatch, generator: torch.Generator):
        """Cross-fit split and stop-grad reward. Returns (RewardOut, score_batch, loss_batch)."""
        if self.cross_fit:
            score_batch, loss_batch = split_query_rows(batch, generator)
        else:
            score_batch = loss_batch = batch
        was_training = self.model.module.training
        self.model.eval()
        try:
            out = self.reward(self.model, score_batch)
        finally:
            if was_training:
                self.model.train()
        return out, score_batch, loss_batch
```
- Add the calibration:
```python
    def _calibrate(self) -> None:
        """Fix β on ``calib_batches`` batches drawn with their own generator.

        A separate generator keeps the training batch stream identical to the uniform
        arm's (paired design).
        """
        from tabzz.priors.running_tilt import RunningNormalizer, calibrate_beta

        cal = torch.Generator().manual_seed(self.calib_seed)
        pool = []
        for _ in range(self.calib_batches):
            b = self.base.sample(self.base.batch_size, generator=cal)
            out, _, _ = self._score(b, cal)
            pool.append(out.g[out.valid])
        g_pool = torch.cat(pool) if pool else torch.zeros(0)
        if g_pool.numel() < 2:
            g_pool = torch.zeros(2)
        beta, log_z = calibrate_beta(g_pool, self.ess_target_frac, beta_max=self.beta_max)
        self._normalizer = RunningNormalizer(beta, log_z, window=self.running_window,
                                             cap=self.weight_cap)
```
- In `sample`, replace the inline scoring with `out, score_batch, loss_batch = self._score(batch,
  generator)` and replace the weights block with:
```python
        saturated = False
        diag: dict = {}
        if self.beta_mode == "running":
            if self._normalizer is None:
                self._calibrate()
            weights = self._normalizer.weights(out.g)
            beta = self._normalizer.beta
            diag = {"log_z": self._normalizer.log_z, "cap_frac": self._normalizer.last_cap_frac,
                    "khat": self._normalizer.khat()}
        else:
            if self.beta_mode == "ess":
                g_valid = out.g[out.valid]
                beta = solve_beta_for_ess(g_valid, self.ess_target_frac, beta_max=self.beta_max)
                self.beta = beta
                if g_valid.numel() >= 2 and float(g_valid.max() - g_valid.min()) >= 1e-12:
                    saturated = (
                        ess_fraction(snis_weights(g_valid, beta)) > self.ess_target_frac + 0.05
                    )
            else:
                beta = self.beta
            weights = snis_weights(out.g, beta)
```
  Then pass `diag=diag` to `WeightedBatch(...)`.
- Add the state methods:
```python
    def state_dict(self) -> dict:
        """β and, in running mode, the normalizer."""
        n = self._normalizer
        return {"beta": self.beta, "normalizer": None if n is None else n.state_dict()}

    def load_state_dict(self, state: dict) -> None:
        """Restore :meth:`state_dict` output.

        Args:
            state: Output of :meth:`state_dict`.
        """
        from tabzz.priors.running_tilt import RunningNormalizer

        self.beta = state["beta"]
        if state["normalizer"] is not None:
            self._normalizer = RunningNormalizer(0.0, 0.0)
            self._normalizer.load_state_dict(state["normalizer"])
```
- `self.base.batch_size` must exist on every prior: `TabICLPrior`, `FamilyMixturePrior` and
  `RegressionMockPrior` have it. If a prior lacks it, fall back to `getattr(self.base,
  "batch_size", 16)`.

`src/tabzz/training/scheme/unified.py`:
- In `__init__`, pass these to `TiltedPrior(...)`:
  `running_window=cfg.running_window, weight_cap=cfg.weight_cap,
  calib_batches=cfg.calib_batches, calib_seed=cfg.calib_seed`.
- In `state_dict`, add `"tilt": self.tilted.state_dict(),`.
- In `load_state_dict`, add `if state.get("tilt") is not None: self.tilted.load_state_dict(state["tilt"])`,
  which keeps old checkpoints loadable.
- In `step`, add `**wb.diag,` to the metrics dict, right after `**adv_metrics,`.

- [ ] **Step 4: Run the tests**

Run: `conda run -n tabzz python -m pytest tests/test_unified_scheme.py tests/test_tilted_prior.py tests/test_resume.py tests/test_tilt.py -q`
Expected: all pass, including the existing tests.

- [ ] **Step 5: Commit**

```bash
git add src/tabzz/config/base.py src/tabzz/priors/tilted_prior.py src/tabzz/training/scheme/unified.py tests/test_unified_scheme.py tests/test_tilted_prior.py
git commit -m "feat(tilt): beta_mode=running — fixed calibrated beta, EMA normalizer, k-hat metrics, resumable"
```

---

### Task 4: Best-of-GBDTs reference (`regret_best`)

**Files:**
- Create: `src/tabzz/priors/baselines/best_of.py`
- Modify: `src/tabzz/priors/baselines/factory.py`, `src/tabzz/priors/baselines/__init__.py`
- Test: `tests/test_best_of_baseline.py`

**Interfaces:**
- Produces:
  - `BestOfBaseline(baselines: list[Baseline])` is called as `(batch) -> Tensor (B,)` and sets
    `last_valid`.
  - `make_baseline("regret_best", loss_fn)` returns the best of CatBoost RMSEWithUncertainty and
    HistGBR with a Gaussian residual.

- [ ] **Step 1: Write the failing tests**

```python
"""Tests for the best-of-baselines reference (RTFM-style regret)."""

import torch

from tabzz.losses.registry import make_loss
from tabzz.priors.baselines import make_baseline
from tabzz.priors.baselines.base import Baseline
from tabzz.priors.baselines.best_of import BestOfBaseline


class _Const(Baseline):
    def __init__(self, vals, valid=None):
        self.vals = torch.tensor(vals)
        self.valid = None if valid is None else torch.tensor(valid)

    def __call__(self, batch):
        if self.valid is not None:
            self.last_valid = self.valid
        return self.vals


def test_best_of_takes_elementwise_min():
    b = BestOfBaseline([_Const([0.3, 0.1]), _Const([0.2, 0.4])])
    assert torch.allclose(b(None), torch.tensor([0.2, 0.1]))
    assert b.last_valid.all()


def test_best_of_ignores_invalid_component():
    b = BestOfBaseline([_Const([0.05, 0.3], valid=[False, True]), _Const([0.2, 0.4])])
    out = b(None)
    assert torch.allclose(out, torch.tensor([0.2, 0.3]))
    assert b.last_valid.tolist() == [True, True]


def test_best_of_all_invalid_marks_invalid():
    b = BestOfBaseline([_Const([0.1], valid=[False]), _Const([0.2], valid=[False])])
    b(None)
    assert b.last_valid.tolist() == [False]


def test_factory_builds_regret_best():
    loss = make_loss("crps", num_quantiles=999)
    b = make_baseline("regret_best", loss)
    assert isinstance(b, BestOfBaseline)
    assert len(b.baselines) == 2
    assert b.requires_proper_loss
```

- [ ] **Step 2: Run them to confirm they fail**

Run: `conda run -n tabzz python -m pytest tests/test_best_of_baseline.py -q`
Expected: FAIL with `ModuleNotFoundError: ... best_of`

- [ ] **Step 3: Implement**

`src/tabzz/priors/baselines/best_of.py`:
```python
"""Best-of-baselines reference: per dataset, the lowest loss among several references.

RTFM (arXiv 2512.03307) rewards regret against the best of a set of baselines; this is the
regression/CRPS form of that reference.
"""

import torch
from torch import Tensor

from tabzz.interfaces.dataset import SyntheticBatch

from .base import Baseline


class BestOfBaseline(Baseline):
    """Element-wise minimum over references that are valid for each dataset.

    A component without ``last_valid`` counts as valid everywhere. A dataset is valid if
    any component is valid for it; its reference is the minimum over the valid ones.

    Args:
        baselines: The component references, scored on the same rule.
    """

    requires_proper_loss = True

    def __init__(self, baselines: list[Baseline]) -> None:
        if not baselines:
            raise ValueError("BestOfBaseline needs at least one baseline")
        self.baselines = baselines

    def __call__(self, batch: SyntheticBatch) -> Tensor:
        """(B,) best reference loss; sets ``last_valid``."""
        scores, valids = [], []
        for b in self.baselines:
            s = b(batch).float()
            v = getattr(b, "last_valid", None)
            scores.append(s)
            valids.append(torch.ones_like(s, dtype=torch.bool) if v is None else v.bool())
        S, V = torch.stack(scores), torch.stack(valids)
        masked = torch.where(V, S, torch.full_like(S, float("inf")))
        best = masked.min(0).values
        self.last_valid = V.any(0)
        return torch.where(self.last_valid, best, torch.zeros_like(best))
```
`last_valid` is set on the instance at call time, which mirrors `RegretBaseline`.

`factory.py`:
- Add `"regret_best"` to the name tuple of the proper-loss branch.
- Before the final `return RegretBaseline(...)`, add:
```python
        if name == "regret_best":
            from .best_of import BestOfBaseline

            return BestOfBaseline([
                RegretBaseline(loss_fn, backend="catboost"),
                RegretBaseline(loss_fn, backend="histgbr"),
            ])
```
  If CatBoost is not installed in the test env, `backend="catboost"` raises at construction. In
  that case use `backend="auto"` for the first component and assert `len == 2` only.
- Update the docstring and error message lists to include `'regret_best'`.

`__init__.py`: export `BestOfBaseline`.

- [ ] **Step 4: Run the tests**

Run: `conda run -n tabzz python -m pytest tests/test_best_of_baseline.py tests/test_baselines.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/tabzz/priors/baselines/best_of.py src/tabzz/priors/baselines/factory.py src/tabzz/priors/baselines/__init__.py tests/test_best_of_baseline.py
git commit -m "feat(baselines): regret_best — best-of-GBDTs reference (RTFM-style)"
```

---

### Task 5: Cell priors for the settings-level tilt

**Files:**
- Modify: `src/tabzz/adapters/tabicl_prior.py`
- Create: `src/tabzz/priors/cells.py`
- Modify: `experiments/paper1/run_experiment.py` (`_make_prior`)
- Test: `tests/test_cells.py`

**Interfaces:**
- Produces:
  - `TabICLPrior(cfg, device, hp_filter: Callable[[dict], bool] | None = None, mix_probas: tuple[float, float] = (0.7, 0.3), max_hp_tries: int = 500)`
  - `hp_bin_edges(n_draws: int = 2000, seed: int = 0) -> dict[str, tuple[float, float]]` returns
    the log-tercile edges of `noise_std` and `init_std`.
  - `make_cell_priors(prior_cfg, device) -> dict[str, TabICLPrior]`, with 12 cells: 9
    `"mlp_n{0,1,2}_i{0,1,2}"` (noise x init terciles) + 3 `"tree_n{0,1,2}"` (noise tercile only
    — TreeSCM ignores `init_std`, so splitting tree cells on it would only duplicate the same
    generator; narrowed from the original 2x3x3=18 design on 2026-10-04).
  - `_make_prior` with `cfg.prior == "cells"` returns `FamilyMixturePrior(make_cell_priors(...))`.

- [ ] **Step 1: Write the failing tests**

```python
"""Tests for the settings-level cell priors (E3, RTFM-style tilt)."""

import pytest
import torch

from tabzz.adapters.tabicl_prior import TabICLPrior
from tabzz.config.base import PriorConfig
from tabzz.priors.cells import hp_bin_edges, make_cell_priors


def _cfg():
    return PriorConfig(task="regression", batch_size=2, max_seq_len=32, max_features=4)


def test_bin_edges_are_increasing_terciles():
    e = hp_bin_edges(n_draws=300, seed=0)
    for k in ("noise_std", "init_std"):
        lo, hi = e[k]
        assert lo < hi


def test_eighteen_cells():
    cells = make_cell_priors(_cfg(), "cpu", edges={"noise_std": (0.01, 0.1), "init_std": (0.5, 1.5)})
    assert len(cells) == 18
    assert "mlp_n0_i0" in cells and "tree_n2_i2" in cells


def test_cell_filter_restricts_hps():
    edges = hp_bin_edges(n_draws=300, seed=0)
    cells = make_cell_priors(_cfg(), "cpu", edges=edges)
    p = cells["mlp_n2_i0"]
    p.sample(2, generator=torch.Generator().manual_seed(0))
    for hp in p.last_hps:
        assert hp["noise_std"] > edges["noise_std"][1]
        assert hp["init_std"] <= edges["init_std"][0]


def test_cell_prior_impossible_filter_raises():
    p = TabICLPrior(_cfg(), "cpu", hp_filter=lambda hp: False, max_hp_tries=20)
    with pytest.raises(RuntimeError, match="hp_filter"):
        p.sample(2, generator=torch.Generator().manual_seed(0))
```

- [ ] **Step 2: Run them to confirm they fail**

Run: `conda run -n tabzz python -m pytest tests/test_cells.py -q`
Expected: FAIL with `ModuleNotFoundError: ... cells`

- [ ] **Step 3: Implement**

`tabicl_prior.py`:
- Extend `__init__` with `hp_filter: Callable[[dict], bool] | None = None, mix_probas:
  tuple[float, float] = (0.7, 0.3), max_hp_tries: int = 500`. Store them, import `Callable` from
  `collections.abc`, and document them in Args.
- Add a helper:
```python
    def _draw_hps(self, n: int) -> list[dict]:
        """Upstream HP draws, rejection-filtered by ``hp_filter`` when set."""
        if self.hp_filter is None:
            return sample_upstream_hp_dicts(n, self.cfg.batch_size_per_gp, device="cpu")
        out: list[dict] = []
        for _ in range(self.max_hp_tries):
            out += [h for h in sample_upstream_hp_dicts(n, 1, device="cpu") if self.hp_filter(h)]
            if len(out) >= n:
                return out[:n]
        raise RuntimeError(f"hp_filter accepted {len(out)}/{n} HP draws in {self.max_hp_tries} tries")
```
- In `_sample_regression`, replace both `sample_upstream_hp_dicts(...)` calls (the initial batch
  draw, and the resample inside the rejection loop, which becomes `self._draw_hps(1)[0]`) with
  `self._draw_hps(...)`.
- Pass `mix_probas=self.mix_probas` to both `generate_scm_dataset_with_oracle(...)` and
  `generate_scm_dataset(...)`.
- With `hp_filter=None` and the default `mix_probas`, behaviour is unchanged. The existing
  determinism tests must still pass.

`src/tabzz/priors/cells.py`:
```python
"""Generator-setting cells for the settings-level (RTFM-style) tilt.

A cell fixes the SCM family (MLP or tree) and a tercile bin of ``noise_std`` and of
``init_std`` — the two HPs that carry what difficulty the HPs explain (difficulty probe,
2026-09-29). The tilt then reweights 2 × 3 × 3 = 18 cells instead of datasets.
"""

import numpy as np

from tabzz.adapters.tabicl_prior import TabICLPrior
from tabzz.adapters.upstream_hp import sample_upstream_hp_dicts
from tabzz.config.base import PriorConfig
from tabzz.utils.seed import preserved_global_rng, seed_all

_KEYS = ("noise_std", "init_std")


def hp_bin_edges(n_draws: int = 2000, seed: int = 0) -> dict[str, tuple[float, float]]:
    """Tercile edges of ``noise_std`` and ``init_std`` under the upstream HP prior.

    Args:
        n_draws: Upstream HP draws used to estimate the terciles.
        seed: Seed for the draws (global RNG state is preserved).

    Returns:
        {key: (lower edge, upper edge)}.
    """
    with preserved_global_rng():
        seed_all(seed)
        hps = sample_upstream_hp_dicts(n_draws, 1, device="cpu")
    edges = {}
    for k in _KEYS:
        v = np.array([float(h[k]) for h in hps])
        lo, hi = np.quantile(v, [1 / 3, 2 / 3])
        edges[k] = (float(lo), float(hi))
    return edges


def _bin(x: float, edges: tuple[float, float]) -> int:
    return 0 if x <= edges[0] else (1 if x <= edges[1] else 2)


def make_cell_priors(
    prior_cfg: PriorConfig, device: str, edges: dict[str, tuple[float, float]] | None = None
) -> dict[str, TabICLPrior]:
    """One restricted TabICLPrior per (family, noise bin, init bin) cell.

    Args:
        prior_cfg: Shared prior configuration.
        device: Torch device string.
        edges: Bin edges; computed with :func:`hp_bin_edges` when None.

    Returns:
        {cell name: prior}, 18 entries named ``"{mlp|tree}_n{0..2}_i{0..2}"``.
    """
    edges = edges or hp_bin_edges()
    cells = {}
    for fam, mix in (("mlp", (1.0, 0.0)), ("tree", (0.0, 1.0))):
        for ni in range(3):
            for ii in range(3):
                def keep(hp: dict, ni: int = ni, ii: int = ii) -> bool:
                    return (_bin(float(hp["noise_std"]), edges["noise_std"]) == ni
                            and _bin(float(hp["init_std"]), edges["init_std"]) == ii)

                cells[f"{fam}_n{ni}_i{ii}"] = TabICLPrior(
                    prior_cfg, device=device, hp_filter=keep, mix_probas=mix
                )
    return cells
```

**Superseded 2026-10-04 (controller ruling):** TreeSCM ignores `init_std` (confirmed by reading
the tree branch of `_build_scm` in `adapters/scm_factory.py` — no `init_std` key is read), so
splitting tree cells by it produced 9 duplicate pairs of identical generators. The implemented
`make_cell_priors` keeps the 9 `mlp_n{0..2}_i{0..2}` cells above but replaces the tree loop with
a single `for ni in range(3)` producing 3 `tree_n{0..2}` cells filtered on `noise_std` alone — 12
cells total, not 18. `tests/test_cells.py::test_twelve_cells` (renamed from
`test_eighteen_cells`) pins the count.

`test_cell_filter_restricts_hps` uses `mlp_n2_i0` with edges estimated from the upstream prior, so
the cell is reachable. Bin 2 means above the upper edge and bin 0 means at or below the lower
edge, matching `_bin`.

`run_experiment.py`, `_make_prior`: before the final `return TabICLPrior(prior_cfg, device=device)`,
add:
```python
    if cfg.prior == "cells":
        from tabzz.priors.cells import make_cell_priors
        from tabzz.priors.family_mixture import FamilyMixturePrior

        return FamilyMixturePrior(make_cell_priors(prior_cfg, device))
```
Also update the docstring's Returns line.

- [ ] **Step 4: Run the tests**

Run: `conda run -n tabzz python -m pytest tests/test_cells.py tests/test_adapters.py tests/test_determinism.py tests/test_oracle_prior.py -q`
Expected: all pass. If `test_cell_filter_restricts_hps` is slow (tree fits) beyond about 20 s,
mark it `@pytest.mark.slow`.

- [ ] **Step 5: Commit**

```bash
git add src/tabzz/adapters/tabicl_prior.py src/tabzz/priors/cells.py experiments/paper1/run_experiment.py tests/test_cells.py
git commit -m "feat(priors): generator-setting cell priors (family x noise/init terciles) for the settings-level tilt"
```

---

### Task 6: E2/E3 configs, plus local smoke runs

**Files:**
- Modify: `experiments/paper1/configs.py`
- Test: `tests/test_experiment_configs.py`

**Interfaces:**
- Consumes: `SchemeConfig.beta_mode="running"` and fields (Task 3); `"regret_best"` (Task 4);
  `prior="cells"` (Task 5).
- Produces: the configs `s_synth_uniform_full` (seeds 0–4), `s_synth_oracle_tilt_rn` (seeds 0–4),
  `s_synth_rtfm_gbdt` and `s_synth_rtfm_oracle` (seeds 0–4), plus their `_tiny` variants.
- **Added 2026-10-04 (controller ruling):** `s_synth_cells_uniform` (prior `"cells"`, reward
  `"oracle"`, adversary `"none"`, seeds 0–4) — the cells-uniform control. It draws one cell per
  batch, uniform over the 12 cells (Task 5), with the same anchor/lr/max_steps/max_seq_len as
  `s_synth_uniform_full`. `s_synth_rtfm_gbdt` and `s_synth_rtfm_oracle` are compared against it
  (not against `s_synth_uniform_full`), since it shares their base (cell-level) distribution;
  seeds are paired by number only, not by exact batch stream, because the per-cell draw differs
  across arms. 5 more runs.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_experiment_configs.py`:
```python
def test_wrapup_configs():
    from experiments.paper1.configs import CONFIGS

    rn = CONFIGS["s_synth_oracle_tilt_rn"]
    assert rn.scheme_cfg.beta_mode == "running" and rn.scheme_cfg.adversary == "reweight"
    assert rn.reward == "oracle_mc" and rn.seeds == [0, 1, 2, 3, 4]
    assert CONFIGS["s_synth_uniform_full"].seeds == [0, 1, 2, 3, 4]
    for name, reward in (("s_synth_rtfm_gbdt", "regret_best"), ("s_synth_rtfm_oracle", "oracle_mc")):
        c = CONFIGS[name]
        assert c.prior == "cells" and c.reward == reward
        assert c.scheme_cfg.adversary == "reshape_family"
        assert c.prior_cfg.oracle_samples == 16
    base = CONFIGS["s_synth_uniform_full"]
    for name in ("s_synth_oracle_tilt_rn", "s_synth_rtfm_gbdt", "s_synth_rtfm_oracle"):
        c = CONFIGS[name]
        assert c.training_cfg.lr == base.training_cfg.lr
        assert c.training_cfg.max_steps == base.training_cfg.max_steps
        assert c.prior_cfg.max_seq_len == base.prior_cfg.max_seq_len
```

- [ ] **Step 2: Run them to confirm they fail**

Run: `conda run -n tabzz python -m pytest tests/test_experiment_configs.py -q -k wrapup`
Expected: FAIL with `KeyError: 's_synth_oracle_tilt_rn'`

- [ ] **Step 3: Implement**

`_make_headline`:
- Add keyword arguments `beta_mode: str | None = None, running_window: int | None = None,
  weight_cap: float | None = None, calib_batches: int | None = None`, documented in Args.
- After the existing `if ess_target_frac is not None:` block, add:
```python
    if beta_mode is not None:
        scheme_cfg.beta_mode = beta_mode
    if running_window is not None:
        scheme_cfg.running_window = running_window
    if weight_cap is not None:
        scheme_cfg.weight_cap = weight_cap
    if calib_batches is not None:
        scheme_cfg.calib_batches = 4 if tiny else calib_batches
```
- `SchemeConfig.__post_init__` already ran, so validate again by calling
  `scheme_cfg.__post_init__()` after these assignments.
- `prior="cells"` is synthetic: the `data=` expression already maps every non-real prior to
  `"synthetic"`.

Replace the synthetic `*[ ... for name, reward, adversary in (...)]` block with:
```python
    *[
        dict(name=name, prior=prior, reward=reward, loss="crps", update="round",
             anchor=0.003, seeds=seeds, lora_rank=0, trainable="full", lr=1e-6,
             adversary=adversary, anchor_kind="l2sp", max_steps=600,
             lr_schedule="cosine", warmup_steps=100, max_seq_len=512, batch_size=16,
             val_every=100, val_seq_len=1024, patience=3, fast_draw=True, oracle_samples=16,
             **extra)
        for name, prior, reward, adversary, seeds, extra in (
            ("s_synth_uniform_full", "tabicl", "oracle", "none", [0, 1, 2, 3, 4], {}),
            ("s_synth_oracle_tilt_full", "tabicl", "oracle_mc", "reweight", [0, 1, 2], {}),
            # E2 (wrap-up): fixed calibrated beta + running normalizer instead of per-batch SNIS.
            ("s_synth_oracle_tilt_rn", "tabicl", "oracle_mc", "reweight", [0, 1, 2, 3, 4],
             dict(beta_mode="running", running_window=64, weight_cap=20.0, calib_batches=64)),
            # E3 (wrap-up): RTFM-style settings-level, unanchored tilt over 12 generator cells
            # (9 MLP noise x init + 3 tree by noise — TreeSCM ignores init_std; Task 5).
            ("s_synth_rtfm_gbdt", "cells", "regret_best", "reshape_family", [0, 1, 2, 3, 4], {}),
            ("s_synth_rtfm_oracle", "cells", "oracle_mc", "reshape_family", [0, 1, 2, 3, 4], {}),
            # E3 control (controller ruling 2026-10-04): cells-uniform, no adversary. Compared
            # against the two RTFM arms above, not against s_synth_uniform_full.
            ("s_synth_cells_uniform", "cells", "oracle", "none", [0, 1, 2, 3, 4], {}),
        )
    ],
```

- [ ] **Step 4: Run the config tests**

Run: `conda run -n tabzz python -m pytest tests/test_experiment_configs.py tests/test_config.py -q`
Expected: all pass.

- [ ] **Step 5: Smoke-run each new config locally with the tiny model**

```bash
for c in s_synth_oracle_tilt_rn_tiny s_synth_rtfm_gbdt_tiny s_synth_rtfm_oracle_tiny s_synth_cells_uniform_tiny; do
  conda run -n tabzz python -m experiments.paper1.run_experiment $c --device cpu --max-steps 6 2>&1 | tail -4
done
```
Expected: each finishes without a traceback. The rn run logs `log_z`, `cap_frac`, `khat`, `w_max`
and `grad_norm`; the rtfm runs log `pi_<cell>`, `family_beta`, `gbar_<cell>` and `grad_norm` keys
(controller ruling 2026-10-04 extended the logged-key prefixes and made refresh steps always
print, since that's when `pi_`/`gbar_`/`family_beta` change); the cells-uniform run logs
`grad_norm`/`w_max` only (no adversary). If a tiny run takes longer than about 5 min on CPU,
rerun it with `--device cuda` on the laptop GPU.

- [ ] **Step 6: Run the full suite, then commit**

Run: `conda run -n tabzz python -m pytest tests/ -q -m ''`
Expected: all pass. Fix any failure before committing.
```bash
git add experiments/paper1/configs.py tests/test_experiment_configs.py
git commit -m "feat(paper1): wrap-up configs — E2 running-normalizer tilt, E3 RTFM-style cell tilts, 5 seeds"
```

---

### Task 7: Paired arm comparison script

**Files:**
- Create: `experiments/paper1/compare_arms.py`
- Test: `tests/test_compare_arms.py`

**Interfaces:**
- Consumes: the sweep's per-seed eval CSVs (columns include `task_id, repeat, fold, crps`) and
  `tabzz.eval.stats.paired_task_level`.
- Produces: `compare(a_csvs: list[Path], b_csvs: list[Path]) -> dict`, plus a CLI that prints
  `diff, se_task, ci95, p, frac_tasks_favoring_a, n_seeds`.

- [ ] **Step 1: Write the failing test**

```python
"""Tests for the paired arm comparison."""

import pandas as pd
import pytest

from experiments.paper1.compare_arms import compare


def _csv(tmp_path, name, seed, offset):
    rows = [dict(task_id=t, repeat=0, fold=f, crps=0.3 + 0.01 * t + offset)
            for t in range(6) for f in range(3)]
    p = tmp_path / f"{name}_s{seed}.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


def test_compare_detects_constant_shift(tmp_path):
    a = [_csv(tmp_path, "a", s, -0.002) for s in range(3)]
    b = [_csv(tmp_path, "b", s, 0.0) for s in range(3)]
    r = compare(a, b)
    assert r["diff"] == pytest.approx(-0.002, abs=1e-9)
    assert r["n_seeds"] == 3
    assert r["frac_tasks_favoring_a"] == 1.0


def test_compare_rejects_mismatched_seed_counts(tmp_path):
    with pytest.raises(ValueError, match="seed"):
        compare([_csv(tmp_path, "a", 0, 0.0)], [])
```

- [ ] **Step 2: Run it to confirm it fails**

Run: `conda run -n tabzz python -m pytest tests/test_compare_arms.py -q`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement**

`experiments/paper1/compare_arms.py`:
```python
"""Paired task-level comparison of two arms (e.g. tilt vs uniform), seed-matched.

Usage:
    python -m experiments.paper1.compare_arms --a runs/x/lr1e-06_g0.003_s{0..4}.csv \
        --b runs/y/lr1e-06_g0.003_s{0..4}.csv
"""

import argparse
from pathlib import Path

import pandas as pd

from tabzz.eval.stats import paired_task_level


def _load(paths: list[Path]) -> pd.DataFrame:
    return pd.concat([pd.read_csv(p).assign(seed=i) for i, p in enumerate(paths)],
                     ignore_index=True)


def compare(a_csvs: list[Path], b_csvs: list[Path]) -> dict:
    """Arm a minus arm b, seeds averaged per split, SE over tasks.

    Args:
        a_csvs: One eval CSV per seed of arm a, in seed order.
        b_csvs: The same seeds of arm b, in the same order.

    Returns:
        Dict with diff, se_task, ci_lo, ci_hi, p, frac_tasks_favoring_a, n_tasks, n_seeds.

    Raises:
        ValueError: If the arms have different seed counts or none.
    """
    if not a_csvs or len(a_csvs) != len(b_csvs):
        raise ValueError(f"need matching seed lists, got {len(a_csvs)} vs {len(b_csvs)} seeds")
    r = paired_task_level(_load(a_csvs), _load(b_csvs))
    return dict(diff=r.mean, se_task=r.se_task, ci_lo=r.ci95[0], ci_hi=r.ci95[1], p=r.p_value,
                frac_tasks_favoring_a=r.frac_tasks_favoring_a, n_tasks=r.n_tasks,
                n_seeds=len(a_csvs))


def main() -> None:
    """CLI: print the paired comparison."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--a", nargs="+", type=Path, required=True)
    p.add_argument("--b", nargs="+", type=Path, required=True)
    args = p.parse_args()
    for k, v in compare(args.a, args.b).items():
        print(f"{k:<24}{v}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the test**

Run: `conda run -n tabzz python -m pytest tests/test_compare_arms.py -q`
Expected: pass.

- [ ] **Step 5: Commit**

```bash
git add experiments/paper1/compare_arms.py tests/test_compare_arms.py
git commit -m "feat(paper1): seed-matched paired arm comparison script"
```

---

### Task 8: Box runs on the A30 (E1, E2, E3)

**Precondition:** the user has unpaused the A30 and sent its IP. Set `IP=<from user>` and
`S="ssh -i ~/.ssh/gpu_cloud -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o LogLevel=ERROR root@$IP"`.

- [ ] **Step 1: Ship the code**

```bash
cd "/c/D/Side Projects/TabZZ"
BOX_HEAD=$($S 'cd /home/tabzz && git rev-parse HEAD')
git bundle create /tmp/wrapup.bundle $BOX_HEAD..HEAD
scp -i ~/.ssh/gpu_cloud -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -q /tmp/wrapup.bundle root@$IP:/home/wrapup.bundle
$S 'cd /home/tabzz && git fetch -q /home/wrapup.bundle HEAD:refs/heads/wrapup && git merge -q --ff-only wrapup && git log --oneline -1'
```
Use the scratchpad directory instead of `/tmp` on Windows.

- [ ] **Step 2: Find the existing run roots and their exact commands**

```bash
$S 'ls /home/tabzz/runs; grep -h "g2_sweep" /home/*.sh | sort -u'
```
Record the `--root`, `--lrs`, `--gammas` and `--train-corpus` used for `g2_corpus_replay_lora`,
`g3_corpus_tilt_lora` and `s_synth_uniform_full`. E1 and the uniform synthetic arm **must** reuse
the same root and arguments, so the sweep skips seeds 0–2 and adds only seeds 3–4.

- [ ] **Step 3: Time each new config (20 steps)**

```bash
$S 'cd /home/tabzz && source .venv/bin/activate && python -m experiments.paper1.g2_sweep --timing s_synth_oracle_tilt_rn,s_synth_rtfm_gbdt,s_synth_rtfm_oracle,s_synth_cells_uniform --root runs/timing_wrapup 2>&1 | tail -8'
```
Report the per-step times and the projected total to the user before launching. Calibration
(64 batches) shows up as a one-off delay in the rn arm. Corpus runs: use the per-run wall time from
the existing logs.

- [ ] **Step 4: Write and launch a resumable queue**

`/home/queue_wrapup.sh`, run sequentially so the 24 GB card holds one training run at a time.
Replace `<...>` with the values from Step 2:
```bash
#!/usr/bin/env bash
cd /home/tabzz && source .venv/bin/activate
export PYTORCH_ALLOC_CONF=expandable_segments:True
run() { python -m experiments.paper1.g2_sweep "$@" >> /home/queue_wrapup.log 2>&1; }
# E1: real corpus, seeds 3-4 for both arms
run --config g2_corpus_replay_lora --root <corpus_uniform_root> --lrs 1e-4 --gammas 0 --seeds 3,4 <train-corpus arg>
run --config g3_corpus_tilt_lora --root <corpus_tilt_root> --lrs 1e-4 --gammas 0 --seeds 3,4 <train-corpus arg>
# E2: synthetic uniform seeds 3-4, running-normalizer tilt seeds 0-4
run --config s_synth_uniform_full --root <synth_uniform_root> --lrs 1e-6 --gammas 0.003 --seeds 3,4
run --config s_synth_oracle_tilt_rn --root runs/synth_oracle_tilt_rn --lrs 1e-6 --gammas 0.003 --seeds 0,1,2,3,4
# E3: settings-level tilts, plus their cells-uniform control (controller ruling 2026-10-04)
run --config s_synth_rtfm_gbdt --root runs/synth_rtfm_gbdt --lrs 1e-6 --gammas 0.003 --seeds 0,1,2,3,4
run --config s_synth_rtfm_oracle --root runs/synth_rtfm_oracle --lrs 1e-6 --gammas 0.003 --seeds 0,1,2,3,4
run --config s_synth_cells_uniform --root runs/synth_cells_uniform --lrs 1e-6 --gammas 0.003 --seeds 0,1,2,3,4
echo QUEUE_DONE >> /home/queue_wrapup.log
```
```bash
$S 'chmod +x /home/queue_wrapup.sh && nohup /home/queue_wrapup.sh > /dev/null 2>&1 &'
```
Watch progress with a local background loop that only checks files (never `pgrep` on a pattern
contained in its own command line):
`until $S 'grep -q QUEUE_DONE /home/queue_wrapup.log'; do sleep 300; done`.
Report each finished arm to the user. After the user pauses the box and sends a new IP, rerun
`queue_wrapup.sh`; every finished artifact is skipped.

- [ ] **Step 5: Copy the results to the laptop**

```bash
for d in <corpus_uniform_root> <corpus_tilt_root> <synth_uniform_root> runs/synth_oracle_tilt_rn runs/synth_rtfm_gbdt runs/synth_rtfm_oracle runs/synth_cells_uniform; do
  scp -r -i ~/.ssh/gpu_cloud -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -q root@$IP:/home/tabzz/$d runs/
done
```

---

### Task 9: Results report

**Files:**
- Create: `docs/reports/2026-10-xx-wrapup-results.md` (use the actual date)
- Modify: `docs/README.md` (index row), `experiments/paper1/RESULTS.md` (entries)

- [ ] **Step 1: Compute the comparisons**

For each pair, run `python -m experiments.paper1.compare_arms --a <arm a seed CSVs> --b <arm b
seed CSVs>`, with seeds in matching order:
- E1: `g3_corpus_tilt_lora` vs `g2_corpus_replay_lora` (5 seeds), and each arm vs `g1.csv`.
- E2: `s_synth_oracle_tilt_rn` vs `s_synth_uniform_full` (5 seeds).
- E3a and E3b: `s_synth_rtfm_gbdt` and `s_synth_rtfm_oracle`, each vs `s_synth_uniform_full` **and**
  vs `s_synth_cells_uniform` (controller ruling 2026-10-04: the cells-uniform control shares the
  RTFM arms' base cell-level distribution, so it is the more apples-to-apples comparison; the
  `s_synth_uniform_full` comparison is kept too since it is what E2 is compared against).
- E2 vs E3b, which isolates anchoring and granularity at a fixed reward.

- [ ] **Step 2: Extract the weight diagnostics from the training logs**

- E2: the distribution of `beta`, the largest realized weight, `khat` over time, `cap_frac`.
- E3: the final π over the cells (`pi_*`), the entropy trajectory, and the mean regret per cell.
- Write a small one-off parsing snippet in the scratchpad, not the repo.

- [ ] **Step 3: Write the report**

Follow the format of `docs/reports/2026-10-02-martingale-gap-report.md`: an outcome-first summary,
the setup, one table per experiment with diff, CI and p, the diagnostics, and what each result
means for the paper. Add an index row in `docs/README.md` and a dated entry in
`experiments/paper1/RESULTS.md`.

- [ ] **Step 4: Commit**

```bash
git add docs/reports/ experiments/paper1/RESULTS.md
git commit -m "docs(reports): wrap-up results — E1 5-seed corpus, E2 running-normalizer tilt, E3 RTFM-style cells"
```
Stage `docs/README.md` by hunk only, because it holds the user's own edits.

---

### Task 10: Paper rewrite (analysis paper)

**Files:**
- Modify: `paper/adversarial-post-training.tex`
- Create: figures under `paper/figs/` regenerated from the probes and runs

- [ ] **Step 1: Build the outline in the .tex**

Replace the section structure with the spec's outline. Keep the existing theory text for Method
(KL-DRO tilt, KL ownership, Danskin, RLHF table) and compress it to about 2 pages. Remove the
anti-collapse claim, or mark it explicitly as not measured.

- [ ] **Step 2: Fill the results sections from the report**

Every number cites its run directory in a LaTeX comment. Sections:
- "Continued training helps a little": E1 uniform and synthetic uniform.
- "Tilts do not help": E1 tilt, E2, E3a and E3b, with the weight diagnostics.
- "Why": GBDT regret is about 0 on about 80% of batches (`docs/reports/2026-09-27-post-training-report.md`),
  plus the difficulty, learnability and hardness probes.

- [ ] **Step 3: Figures**

Regenerate the difficulty, learnability and hardness figures with the existing probes
(`experiments/paper1/*_probe.py`), saving PNG/PDF via a small plotting snippet. Also add E2's
weight and k̂ traces and E3's π-over-cells trajectory.

- [ ] **Step 4: Related work and limitations**

- Related work: RTFM, APT, PAIRED, Real-TabPFN, Mitra, O'Prior, plus the DRO and hard-example
  family (Group-DRO, DR-MAML, Byrd and Lipton, Arnold et al.) flagged as missing by the referee
  report.
- Limitations: one model; IID tasks of at most 10k rows; small effects.

- [ ] **Step 5: Compile and commit**

```bash
cd paper && pdflatex adversarial-post-training.tex && bibtex adversarial-post-training; pdflatex adversarial-post-training.tex; pdflatex adversarial-post-training.tex
cd .. && git add paper/adversarial-post-training.tex paper/adversarial-post-training.pdf paper/figs
git commit -m "docs(paper): rewrite as analysis paper — regret-tilted post-training does not help TabICL-v2, and why"
```
Then ask the user to review the PDF.
