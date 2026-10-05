# tests/test_tabicl_head.py
import torch

from tabzz.adapters.tabicl_model import TabICLModel
from tabzz.config.base import ModelConfig
from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.losses.monotone_head import MonotoneQuantileHead

DEVICE = "cpu"  # suite is CPU-only; real-scale GPU checks are one-off probes


def _reg_batch(B=2, T=24, H=8, train_n=16):
    return SyntheticBatch(
        X=torch.randn(B, T, H, device=DEVICE),
        y=torch.randn(B, T, device=DEVICE),  # continuous targets
        d=torch.full((B,), H, dtype=torch.long, device=DEVICE),
        seq_lens=torch.full((B,), T, dtype=torch.long, device=DEVICE),
        train_sizes=torch.full((B,), train_n, dtype=torch.long, device=DEVICE),
        task="regression",
    )


def test_regression_model_uses_monotone_head():
    cfg = ModelConfig.tiny()
    cfg.task = "regression"
    model = TabICLModel(cfg, device=DEVICE)
    assert isinstance(model.module.icl_predictor.decoder, MonotoneQuantileHead)


def test_forward_train_emits_monotone_quantiles():
    cfg = ModelConfig.tiny()
    cfg.task = "regression"
    model = TabICLModel(cfg, device=DEVICE)
    q = model.forward_train(_reg_batch())  # (B, test_size, num_quantiles)
    assert q.shape[0] == 2 and q.shape[-1] == cfg.num_quantiles
    diffs = q[..., 1:] - q[..., :-1]
    assert (diffs >= -1e-5).all()
