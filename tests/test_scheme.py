import torch
import pytest
from tabzz.adapters.tabicl_prior import TabICLPrior
from tabzz.adapters.tabicl_model import TabICLModel
from tabzz.config.base import ModelConfig, PriorConfig, TiltConfig
from tabzz.losses.nll import NLLLoss
from tabzz.priors.baselines import SurrogateBaseline
from tabzz.priors.tilted_prior import TiltedPrior
from tabzz.training.scheme import AlternatingScheme
from tabzz.utils.seed import set_seed


@pytest.fixture
def scheme_components():
    set_seed(0)
    device = "cpu"
    model = TabICLModel(ModelConfig.tiny(), device=device)
    base_prior = TabICLPrior(PriorConfig(batch_size=4, max_features=8, max_seq_len=64), device=device)
    baseline = SurrogateBaseline(n_neighbors=2)
    loss_fn = NLLLoss()
    tilted = TiltedPrior(base_prior, model, baseline, loss_fn, beta=1.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    tilt_cfg = TiltConfig(beta=1.0, baseline="surrogate")
    return AlternatingScheme(model, tilted, loss_fn, optimizer, tilt_cfg)


def test_scheme_step_returns_metrics(scheme_components):
    scheme = scheme_components
    g = torch.Generator()
    g.manual_seed(0)
    metrics = scheme.step(generator=g)
    assert "loss" in metrics
    assert "mean_excess" in metrics
    assert isinstance(metrics["loss"], float)
    assert isinstance(metrics["mean_excess"], float)


def test_scheme_loss_positive(scheme_components):
    scheme = scheme_components
    g = torch.Generator()
    g.manual_seed(1)
    metrics = scheme.step(generator=g)
    assert metrics["loss"] > 0


def test_scheme_runs_multiple_steps(scheme_components):
    scheme = scheme_components
    g = torch.Generator()
    g.manual_seed(2)
    for i in range(5):
        metrics = scheme.step(generator=g)
    assert metrics["loss"] > 0


def test_scheme_mean_excess_nonnegative(scheme_components):
    scheme = scheme_components
    g = torch.Generator()
    g.manual_seed(3)
    metrics = scheme.step(generator=g)
    assert metrics["mean_excess"] >= 0


# ---------------------------------------------------------------------------
# Learnable HP Prior integration tests
# ---------------------------------------------------------------------------

from tabzz.config.base import LearnableHPConfig
from tabzz.priors.learnable_hp_prior import LearnableHPPrior
from tabzz.priors.baselines import ProgressBaseline


def _make_learnable_scheme():
    model = TabICLModel(ModelConfig.tiny(), device="cpu")
    prior = LearnableHPPrior(
        cfg=LearnableHPConfig(),
        prior_cfg=PriorConfig(batch_size=2, max_features=5, max_seq_len=16),
        device="cpu",
    )
    baseline = ProgressBaseline()
    loss_fn = NLLLoss()
    tilted = TiltedPrior(base=prior, model=model, baseline=baseline, loss_fn=loss_fn, beta=1.0)
    theta_opt = torch.optim.SGD(model.parameters(), lr=1e-4)
    phi_opt = torch.optim.SGD(prior.parameters(), lr=1e-3)
    scheme = AlternatingScheme(
        model=model,
        tilted_prior=tilted,
        loss_fn=loss_fn,
        optimizer=theta_opt,
        tilt_cfg=TiltConfig(phi_steps_per_theta_step=1),
        phi_optimizer=phi_opt,
        guard_cfg=LearnableHPConfig(),
    )
    return scheme, prior


def test_scheme_step_returns_phi_monitoring_keys():
    scheme, _ = _make_learnable_scheme()
    g = torch.Generator().manual_seed(0)
    metrics = scheme.step(g)
    assert "kl_phi" in metrics
    assert "mean_phi_entropy" in metrics


def test_phi_params_updated_after_step():
    scheme, prior = _make_learnable_scheme()
    phi_before = {k: v.detach().clone() for k, v in prior.phi.items()}
    g = torch.Generator().manual_seed(0)
    scheme.step(g)
    changed = any(
        not torch.allclose(phi_before[k], prior.phi[k].detach())
        for k in prior.phi
    )
    assert changed, "phi params should change after a step with phi_optimizer"


def test_scheme_backward_compat_no_phi_optimizer():
    """AlternatingScheme without phi_optimizer still works (existing tests)."""
    model = TabICLModel(ModelConfig.tiny(), device="cpu")
    prior = LearnableHPPrior(
        cfg=LearnableHPConfig(),
        prior_cfg=PriorConfig(batch_size=2, max_features=5, max_seq_len=16),
        device="cpu",
    )
    tilted = TiltedPrior(
        base=prior, model=model,
        baseline=ProgressBaseline(), loss_fn=NLLLoss(), beta=1.0,
    )
    scheme = AlternatingScheme(
        model=model,
        tilted_prior=tilted,
        loss_fn=NLLLoss(),
        optimizer=torch.optim.SGD(model.parameters(), lr=1e-4),
        tilt_cfg=TiltConfig(),
    )
    g = torch.Generator().manual_seed(0)
    metrics = scheme.step(g)
    assert "loss" in metrics  # base keys still present
