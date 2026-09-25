import pytest
import torch.nn as nn

from tabzz.adapters.lora import LoRALinear, apply_lora, set_trainable
from tests.helpers import tiny_regression_model


def _lora_numel(module):
    lora_mods = (m for m in module.modules() if isinstance(m, LoRALinear))
    return sum(m.A.weight.numel() + m.B.weight.numel() for m in lora_mods)


def test_lora_mode_trains_only_ab():
    """F2: with LoRA, *only* A/B train — not in_proj, norms, y_encoder, decoder."""
    model = tiny_regression_model(lora_rank=4)
    n_train = sum(p.numel() for p in model.trainable_parameters())
    assert n_train == _lora_numel(model.module)


def test_full_mode_trains_everything():
    model = tiny_regression_model()
    set_trainable(model.module, "full")
    assert all(p.requires_grad for p in model.module.parameters())


def test_lora_mode_without_lora_raises():
    with pytest.raises(ValueError, match="LoRA"):
        set_trainable(tiny_regression_model().module, "lora")


class _Stub(nn.Module):
    """Mimics the released TabICL layout: plain Sequential decoder."""

    def __init__(self):
        super().__init__()
        self.col_embedder = nn.Linear(2, 2)
        self.row_interactor = nn.Linear(2, 2)
        self.icl_predictor = nn.Module()
        self.icl_predictor.tf_icl = nn.Module()
        self.icl_predictor.tf_icl.blocks = nn.ModuleList()
        self.icl_predictor.decoder = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 999))


def test_released_decoder_gets_lora():
    m = _Stub()
    apply_lora(m, rank=4, alpha=16.0, target_stages=["icl", "head"])
    assert isinstance(m.icl_predictor.decoder[0], LoRALinear)
    assert isinstance(m.icl_predictor.decoder[2], LoRALinear)
    set_trainable(m, "lora")
    assert sum(p.numel() for p in m.parameters() if p.requires_grad) == _lora_numel(m)
