import numpy as np
import pytest
import torch

from tabzz.adapters.tabicl_model import TabICLModel
from tabzz.config.base import ModelConfig
from tabzz.eval.tabarena.pipeline import batch_from_split


@pytest.mark.slow
def test_pretrained_loads_and_forwards():
    """Released weights load (grouped arch) and forward_train produces quantiles."""
    cfg = ModelConfig(task="regression", num_quantiles=999, lora_rank=0, pretrained=True)
    model = TabICLModel(cfg, device="cpu")
    # A single fixed-feature dataset (what forward_train sees per batch slot).
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 5)).astype("float32")
    y = (X @ rng.normal(size=5)).astype("float32")
    batch = batch_from_split(X, y, np.arange(40), np.arange(40, 60), device="cpu")
    model.eval()
    with torch.no_grad():
        q = model.forward_train(batch)
    assert q.shape == (1, 20, 999)
    assert torch.isfinite(q).all()


@pytest.mark.slow
def test_pretrained_config_flag_selects_pretrained():
    cfg = ModelConfig(task="regression", pretrained=True, lora_rank=16)
    model = TabICLModel(cfg, device="cpu")
    # LoRA applied on top of the pretrained (grouped) base → module has params.
    assert sum(p.numel() for p in model.module.parameters()) > 10_000_000
