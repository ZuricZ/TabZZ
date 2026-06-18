import time

import torch
import pytest
from tabzz.adapters.tabicl_prior import TabICLPrior
from tabzz.config.base import PriorConfig
from tabzz.interfaces.dataset import SyntheticBatch


@pytest.fixture
def tiny_prior():
    cfg = PriorConfig(batch_size=4, max_features=8, max_seq_len=64)
    return TabICLPrior(cfg, device="cpu")


def test_tabicl_prior_sample_shapes(tiny_prior):
    g = torch.Generator()
    g.manual_seed(0)
    batch = tiny_prior.sample(4, generator=g)
    assert isinstance(batch, SyntheticBatch)
    assert batch.X.shape[0] == 4
    assert batch.y.shape[0] == 4
    assert batch.d.shape == (4,)
    assert batch.train_sizes.shape == (4,)


def test_tabicl_prior_train_test_sizes(tiny_prior):
    g = torch.Generator()
    g.manual_seed(1)
    batch = tiny_prior.sample(4, generator=g)
    for i in range(4):
        n_train = int(batch.train_sizes[i].item())
        seq_len = int(batch.seq_lens[i].item())
        assert 1 <= n_train < seq_len


def test_tabicl_prior_regression_continuous_and_bounded():
    cfg = PriorConfig(batch_size=3, max_features=8, max_seq_len=32, task="regression")
    prior = TabICLPrior(cfg, device="cpu")
    g = torch.Generator()
    g.manual_seed(0)
    t0 = time.perf_counter()
    batch = prior.sample(3, generator=g)
    elapsed = time.perf_counter() - t0
    assert batch.task == "regression"
    assert batch.X.shape == (3, 32, 8)
    assert batch.y.shape == (3, 32)
    assert batch.y.dtype == torch.float32
    assert torch.isfinite(batch.y).all()
    assert torch.unique(batch.y).numel() > 10   # continuous, not bucketed
    assert elapsed < 60.0                        # bounded: no classification hang


from tabzz.adapters.tabicl_model import TabICLModel
from tabzz.config.base import ModelConfig


@pytest.fixture
def tiny_model():
    cfg = ModelConfig.tiny()
    return TabICLModel(cfg, device="cpu")


def test_tabicl_model_forward_shape(tiny_model, tiny_prior):
    g = torch.Generator()
    g.manual_seed(2)
    batch = tiny_prior.sample(4, generator=g)
    tiny_model.module.train()
    logits = tiny_model.forward_train(batch)
    B = batch.X.shape[0]
    assert logits.shape[0] == B
    assert logits.shape[2] == ModelConfig.tiny().max_classes
    assert logits.requires_grad


def test_tabicl_model_eval_no_grad(tiny_model, tiny_prior):
    g = torch.Generator()
    g.manual_seed(3)
    batch = tiny_prior.sample(4, generator=g)
    tiny_model.module.eval()
    with torch.no_grad():
        logits = tiny_model.forward_train(batch)
    assert not logits.requires_grad
