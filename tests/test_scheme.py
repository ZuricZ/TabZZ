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
