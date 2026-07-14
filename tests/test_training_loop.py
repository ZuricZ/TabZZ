import pytest
import torch

from tabzz.adapters.tabicl_model import TabICLModel
from tabzz.adapters.tabicl_prior import TabICLPrior
from tabzz.config.base import ModelConfig, PriorConfig
from tabzz.eval.synthetic import eval_synthetic
from tabzz.losses.nll import NLLLoss
from tabzz.training.loop import TrainState, train_step
from tabzz.utils.seed import set_seed


@pytest.fixture
def setup():
    set_seed(0)
    device = "cpu"
    model = TabICLModel(ModelConfig.tiny(), device=device)
    prior = TabICLPrior(PriorConfig(batch_size=4, max_features=8, max_seq_len=64), device=device)
    loss_fn = NLLLoss()
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=1e-3)
    return model, prior, loss_fn, optimizer


def test_train_step_returns_scalar_loss(setup):
    model, prior, loss_fn, optimizer = setup
    g = torch.Generator()
    g.manual_seed(0)
    batch = prior.sample(4, generator=g)
    state = TrainState(step=0)
    loss_val = train_step(model, batch, loss_fn, optimizer, state)
    assert isinstance(loss_val, float)
    assert loss_val > 0


@pytest.mark.slow
def test_loss_decreases_over_steps(setup):
    model, prior, loss_fn, optimizer = setup
    g = torch.Generator()
    g.manual_seed(10)
    losses = []
    state = TrainState(step=0)
    for _ in range(20):
        batch = prior.sample(4, generator=g)
        loss_val = train_step(model, batch, loss_fn, optimizer, state)
        losses.append(loss_val)
        state.step += 1
    # not strictly decreasing but shouldn't explode
    assert losses[-1] < losses[0] * 2.0


def test_eval_synthetic_returns_float(setup):
    model, prior, loss_fn, *_ = setup
    g = torch.Generator()
    g.manual_seed(99)
    val_loss = eval_synthetic(model, prior, loss_fn, num_batches=2, generator=g)
    assert isinstance(val_loss, float)
    assert val_loss > 0
