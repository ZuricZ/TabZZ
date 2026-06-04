from tabzz.config.base import LearnableHPConfig


def test_learnable_hp_config_defaults():
    cfg = LearnableHPConfig()
    assert cfg.phi_lr == 1e-3
    assert cfg.kl_weight == 0.1
    assert cfg.entropy_weight == 0.1
    assert cfg.min_entropy == 0.3
    assert cfg.reparam is False


import torch
import torch.nn as nn
from tabzz.adapters.scm_factory import generate_scm_dataset


def test_generate_scm_dataset_shapes():
    hp_dict = {
        "is_causal": True,
        "num_causes": 5,
        "y_is_effect": True,
        "in_clique": False,
        "sort_features": True,
        "num_layers": 3,
        "hidden_dim": 20,
        "mlp_activations": nn.Tanh,
        "init_std": 1.0,
        "block_wise_dropout": True,
        "mlp_dropout_prob": 0.1,
        "sampling": "normal",
        "pre_sample_cause_stats": False,
        "noise_std": 0.01,
        "pre_sample_noise_std": False,
        "multiclass_type": "value",
    }
    X, y, d = generate_scm_dataset(
        hp_dict=hp_dict,
        seq_len=32,
        num_features=5,
        train_size=20,
        max_features=10,
        max_classes=5,
        device="cpu",
    )
    assert X.shape == (32, 10), f"Expected (32, 10), got {X.shape}"
    assert y.shape == (32,)
    assert d.shape == ()
    assert d.item() > 0
