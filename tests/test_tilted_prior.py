import pytest
import torch

from tabzz.adapters.tabicl_model import TabICLModel
from tabzz.adapters.tabicl_prior import TabICLPrior
from tabzz.config.base import ModelConfig, PriorConfig
from tabzz.losses.nll import NLLLoss
from tabzz.priors.baselines import SurrogateBaseline
from tabzz.priors.tilted_prior import TiltedPrior, WeightedBatch


@pytest.fixture
def components():
    prior = TabICLPrior(PriorConfig(batch_size=4, max_features=8, max_seq_len=64), device="cpu")
    model = TabICLModel(ModelConfig.tiny(), device="cpu")
    baseline = SurrogateBaseline(n_neighbors=2)
    loss_fn = NLLLoss()
    return prior, model, baseline, loss_fn


def test_tilted_prior_returns_weighted_batch(components):
    prior, model, baseline, loss_fn = components
    tilted = TiltedPrior(prior, model, baseline, loss_fn, beta=1.0)
    g = torch.Generator()
    g.manual_seed(0)
    wb = tilted.sample(4, generator=g)
    assert isinstance(wb, WeightedBatch)
    assert wb.weights.shape == (4,)
    assert torch.allclose(wb.weights.sum(), torch.tensor(1.0), atol=1e-5)


def test_tilted_prior_beta_zero_uniform_weights(components):
    prior, model, baseline, loss_fn = components
    tilted = TiltedPrior(prior, model, baseline, loss_fn, beta=0.0)
    g = torch.Generator()
    g.manual_seed(1)
    wb = tilted.sample(4, generator=g)
    expected = torch.full((4,), 0.25)
    assert torch.allclose(wb.weights, expected, atol=1e-5)


def test_tilted_prior_weights_nonnegative(components):
    prior, model, baseline, loss_fn = components
    tilted = TiltedPrior(prior, model, baseline, loss_fn, beta=2.0)
    g = torch.Generator()
    g.manual_seed(2)
    wb = tilted.sample(4, generator=g)
    assert (wb.weights >= 0).all()


@pytest.mark.slow
def test_tilted_prior_excess_nonnegative(components):
    prior, model, baseline, loss_fn = components
    tilted = TiltedPrior(prior, model, baseline, loss_fn, beta=1.0)
    g = torch.Generator()
    g.manual_seed(3)
    wb = tilted.sample(4, generator=g)
    assert (wb.excess >= 0).all()


def test_tilted_prior_model_restored_to_train(components):
    prior, model, baseline, loss_fn = components
    model.module.train()
    tilted = TiltedPrior(prior, model, baseline, loss_fn, beta=1.0)
    g = torch.Generator()
    g.manual_seed(4)
    tilted.sample(4, generator=g)
    assert model.module.training  # must be restored to train after stop-grad forward


def test_scheme_config_accepts_running_mode():
    from tabzz.config.base import SchemeConfig

    cfg = SchemeConfig(beta_mode="running", running_window=16, weight_cap=5.0)
    assert cfg.beta_mode == "running"
    with pytest.raises(ValueError):
        SchemeConfig(beta_mode="running", running_window=0)
