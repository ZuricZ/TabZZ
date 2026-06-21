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
