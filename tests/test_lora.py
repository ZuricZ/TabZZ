import torch
import torch.nn as nn

from tabzz.config.base import ModelConfig
from tabzz.adapters.tabicl_model import TabICLModel
from tabzz.adapters.lora import LoRALinear, apply_lora


def test_lora_linear_output_shape():
    base = nn.Linear(8, 16)
    lora = LoRALinear(base, rank=4, alpha=8.0)
    x = torch.randn(3, 8)
    out = lora(x)
    assert out.shape == (3, 16)


def test_lora_linear_base_frozen():
    base = nn.Linear(8, 16)
    lora = LoRALinear(base, rank=4, alpha=8.0)
    assert not lora.base.weight.requires_grad


def test_lora_linear_ab_trainable():
    base = nn.Linear(8, 16)
    lora = LoRALinear(base, rank=4, alpha=8.0)
    assert lora.A.weight.requires_grad
    assert lora.B.weight.requires_grad


def test_lora_linear_b_init_zero():
    base = nn.Linear(8, 16)
    lora = LoRALinear(base, rank=4, alpha=8.0)
    assert lora.B.weight.abs().max().item() == 0.0


def test_lora_linear_at_init_equals_base():
    """At init B=0, so LoRALinear(x) == base(x)."""
    torch.manual_seed(0)
    base = nn.Linear(8, 16)
    lora = LoRALinear(base, rank=4, alpha=8.0)
    x = torch.randn(5, 8)
    with torch.no_grad():
        assert torch.allclose(lora(x), base(x))


def test_model_config_lora_defaults():
    cfg = ModelConfig()
    assert cfg.lora_rank == 0
    assert cfg.lora_alpha == 16.0


def test_model_config_lora_stages_default():
    cfg = ModelConfig()
    assert cfg.lora_stages == ["icl", "head"]


def test_tabicl_model_no_lora_unchanged():
    """lora_rank=0 (default) leaves model identical to before."""
    cfg = ModelConfig.tiny()
    model = TabICLModel(cfg, device="cpu")
    lora_modules = [m for m in model.module.modules() if isinstance(m, LoRALinear)]
    assert len(lora_modules) == 0


def test_tabicl_model_lora_applied():
    """lora_rank>0 installs LoRALinear in ICL blocks."""
    cfg = ModelConfig.tiny()
    cfg.lora_rank = 4
    cfg.lora_stages = ["icl"]
    model = TabICLModel(cfg, device="cpu")
    lora_modules = [m for m in model.module.modules() if isinstance(m, LoRALinear)]
    assert len(lora_modules) > 0


def test_tabicl_model_lora_icl_count():
    """tiny() has icl_num_blocks=2, so 3 LoRALinear per block = 6 total for icl stage."""
    cfg = ModelConfig.tiny()
    cfg.lora_rank = 4
    cfg.lora_stages = ["icl"]
    model = TabICLModel(cfg, device="cpu")
    lora_modules = [m for m in model.module.modules() if isinstance(m, LoRALinear)]
    # 2 blocks × 3 linears (out_proj, linear1, linear2) = 6
    assert len(lora_modules) == 6


def test_tabicl_model_lora_only_lora_params_train():
    """With LoRA, only LoRA A/B params require grad; base weights frozen."""
    cfg = ModelConfig.tiny()
    cfg.lora_rank = 4
    cfg.lora_stages = ["icl"]
    model = TabICLModel(cfg, device="cpu")
    for m in model.module.modules():
        if isinstance(m, LoRALinear):
            assert m.A.weight.requires_grad
            assert m.B.weight.requires_grad
            assert not m.base.weight.requires_grad


def test_tabicl_model_lora_embedder_frozen():
    """col_embedder and row_interactor are frozen when LoRA is active."""
    cfg = ModelConfig.tiny()
    cfg.lora_rank = 4
    cfg.lora_stages = ["icl"]
    model = TabICLModel(cfg, device="cpu")
    for p in model.module.col_embedder.parameters():
        assert not p.requires_grad
    for p in model.module.row_interactor.parameters():
        assert not p.requires_grad


def test_tabicl_model_lora_forward_train():
    """LoRA model runs forward_train without error."""
    from tabzz.interfaces.dataset import SyntheticBatch
    cfg = ModelConfig.tiny()
    cfg.lora_rank = 4
    cfg.lora_stages = ["icl"]
    model = TabICLModel(cfg, device="cpu")
    B, T, H = 2, 16, 8
    batch = SyntheticBatch(
        X=torch.randn(B, T, H),
        y=torch.randint(0, 3, (B, T)),
        d=torch.full((B,), H, dtype=torch.long),
        seq_lens=torch.full((B,), T, dtype=torch.long),
        train_sizes=torch.full((B,), 12, dtype=torch.long),
    )
    out = model.forward_train(batch)
    assert out.shape[0] == B
    assert torch.isfinite(out).all()
