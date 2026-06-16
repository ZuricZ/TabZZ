"""Tests for P5 saddle-scheme polish: stop-grad toggle, ESS-targeted beta, metrics."""

import torch
import pytest

from tabzz.config.base import TiltConfig, ModelConfig, PriorConfig, LearnableHPConfig
from tabzz.adapters.tabicl_model import TabICLModel
from tabzz.adapters.tabicl_prior import TabICLPrior
from tabzz.losses.nll import NLLLoss
from tabzz.priors.baselines import SurrogateBaseline
from tabzz.priors.tilted_prior import TiltedPrior
from tabzz.training.scheme import AlternatingScheme
from tabzz.utils.seed import set_seed


# ---------------------------------------------------------------------------
# P5a — TiltConfig new fields
# ---------------------------------------------------------------------------

def test_tiltconfig_has_beta_mode():
    cfg = TiltConfig()
    assert cfg.beta_mode == "fixed"
    assert cfg.stop_grad is True
    assert cfg.ess_target_frac == 0.5


def test_tiltconfig_beta_mode_ess():
    cfg = TiltConfig(beta_mode="ess", ess_target_frac=0.3)
    assert cfg.beta_mode == "ess"
    assert cfg.ess_target_frac == 0.3


def test_tiltconfig_stop_grad_false():
    cfg = TiltConfig(stop_grad=False)
    assert cfg.stop_grad is False


# ---------------------------------------------------------------------------
# P5b — solve_beta_for_ess
# ---------------------------------------------------------------------------

def test_solve_beta_for_ess_importable():
    from tabzz.priors.tilt import solve_beta_for_ess
    assert callable(solve_beta_for_ess)


def test_solve_beta_for_ess_returns_float():
    from tabzz.priors.tilt import solve_beta_for_ess
    g = torch.tensor([0.1, 0.5, 1.2, 0.3, 0.8])
    beta = solve_beta_for_ess(g, target_frac=0.5)
    assert isinstance(beta, float)
    assert beta >= 0.0


def test_solve_beta_for_ess_uniform_g():
    """With uniform g, all weights are equal regardless of beta → ESS = B always.

    Bisection will push beta to beta_max side (ESS never drops below B).
    Behaviour: returns a finite float.
    """
    from tabzz.priors.tilt import solve_beta_for_ess
    g = torch.ones(10)
    beta = solve_beta_for_ess(g, target_frac=0.5)
    assert isinstance(beta, float) and beta >= 0.0


def test_solve_beta_for_ess_concentrated():
    """One extreme outlier — need positive beta to reduce ESS from B toward 1."""
    from tabzz.priors.tilt import solve_beta_for_ess
    g = torch.tensor([0.0, 0.0, 0.0, 0.0, 10.0])
    # At beta=0: ESS=5 (frac=1.0). At large beta: ESS≈1 (frac=0.2).
    # target_frac=0.5 needs ESS=2.5 → positive beta.
    beta = solve_beta_for_ess(g, target_frac=0.5)
    assert beta > 0.0


def test_solve_beta_for_ess_monotone():
    """Higher target_frac (want more uniform weights) → lower beta."""
    from tabzz.priors.tilt import solve_beta_for_ess
    g = torch.tensor([0.1, 0.3, 1.5, 0.8, 0.2])
    beta_high_frac = solve_beta_for_ess(g, target_frac=0.8)  # close to uniform
    beta_low_frac = solve_beta_for_ess(g, target_frac=0.3)   # more peaked
    assert beta_high_frac <= beta_low_frac


def test_solve_beta_for_ess_ess_near_target():
    """Returned beta should give ESS / B close to target_frac."""
    from tabzz.priors.tilt import solve_beta_for_ess
    g = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
    target = 0.6
    beta = solve_beta_for_ess(g, target_frac=target, n_iter=60)
    B = g.shape[0]
    log_w = beta * g
    log_w = log_w - log_w.max()
    w = log_w.exp()
    ess_frac = float((w.sum() ** 2) / ((w ** 2).sum())) / B
    assert abs(ess_frac - target) < 0.05


# ---------------------------------------------------------------------------
# P5c — step() returns "beta" and "ess_frac"
# ---------------------------------------------------------------------------

def _make_scheme(tilt_cfg: TiltConfig) -> AlternatingScheme:
    set_seed(0)
    model = TabICLModel(ModelConfig.tiny(), device="cpu")
    prior = TabICLPrior(
        PriorConfig(batch_size=4, max_features=8, max_seq_len=64), device="cpu"
    )
    baseline = SurrogateBaseline(n_neighbors=2)
    loss_fn = NLLLoss()
    tilted = TiltedPrior(prior, model, baseline, loss_fn, beta=tilt_cfg.beta)
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=1e-3)
    return AlternatingScheme(model, tilted, loss_fn, optimizer, tilt_cfg)


def test_scheme_step_returns_beta_and_ess():
    scheme = _make_scheme(TiltConfig(beta=1.0))
    g = torch.Generator()
    g.manual_seed(0)
    metrics = scheme.step(generator=g)
    assert "beta" in metrics
    assert "ess_frac" in metrics
    assert isinstance(metrics["beta"], float)
    assert isinstance(metrics["ess_frac"], float)
    assert 0.0 < metrics["ess_frac"] <= 1.0


def test_scheme_step_beta_matches_tilt_cfg_fixed():
    """In 'fixed' mode the returned beta should equal TiltConfig.beta."""
    cfg = TiltConfig(beta=2.5, beta_mode="fixed")
    scheme = _make_scheme(cfg)
    g = torch.Generator()
    g.manual_seed(1)
    metrics = scheme.step(generator=g)
    assert metrics["beta"] == pytest.approx(2.5)


def test_scheme_ess_mode_uses_dynamic_beta():
    """In 'ess' mode the effective beta should differ across steps with varied g."""
    set_seed(0)
    model = TabICLModel(ModelConfig.tiny(), device="cpu")
    prior = TabICLPrior(
        PriorConfig(batch_size=4, max_features=8, max_seq_len=64), device="cpu"
    )
    baseline = SurrogateBaseline(n_neighbors=2)
    loss_fn = NLLLoss()
    cfg = TiltConfig(beta=1.0, beta_mode="ess", ess_target_frac=0.5)
    tilted = TiltedPrior(prior, model, baseline, loss_fn, beta=cfg.beta)
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=1e-3)
    scheme = AlternatingScheme(model, tilted, loss_fn, optimizer, cfg)

    g = torch.Generator()
    betas = []
    for seed in range(5):
        g.manual_seed(seed)
        metrics = scheme.step(generator=g)
        betas.append(metrics["beta"])

    # Dynamic beta should vary (not all the same), and all should be floats >= 0.
    assert all(isinstance(b, float) and b >= 0.0 for b in betas)
    # We expect at least some variation across steps.
    assert not all(b == betas[0] for b in betas), "ESS-mode beta should vary across steps"


# ---------------------------------------------------------------------------
# P5a — stop_grad=False does not crash
# ---------------------------------------------------------------------------

def test_stop_grad_false_does_not_crash():
    """stop_grad=False variant (two-timescale) should run without errors."""
    cfg = TiltConfig(beta=1.0, stop_grad=False)
    scheme = _make_scheme(cfg)
    g = torch.Generator()
    g.manual_seed(0)
    metrics = scheme.step(generator=g)
    assert "loss" in metrics
    assert torch.isfinite(torch.tensor(metrics["loss"]))


def test_stop_grad_true_vs_false_both_produce_finite_loss():
    """Both stop_grad settings should produce finite losses."""
    for stop_grad in (True, False):
        set_seed(42)
        cfg = TiltConfig(beta=1.0, stop_grad=stop_grad)
        scheme = _make_scheme(cfg)
        g = torch.Generator()
        g.manual_seed(42)
        metrics = scheme.step(generator=g)
        assert torch.isfinite(torch.tensor(metrics["loss"])), (
            f"Non-finite loss with stop_grad={stop_grad}"
        )


# ---------------------------------------------------------------------------
# Backward-compat: existing keys still present
# ---------------------------------------------------------------------------

def test_step_existing_keys_still_present():
    scheme = _make_scheme(TiltConfig())
    g = torch.Generator()
    g.manual_seed(0)
    metrics = scheme.step(generator=g)
    for key in ("loss", "mean_excess", "kl_phi", "mean_phi_entropy"):
        assert key in metrics, f"Missing key: {key}"
