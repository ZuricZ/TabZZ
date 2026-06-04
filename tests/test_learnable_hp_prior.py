from tabzz.config.base import LearnableHPConfig


def test_learnable_hp_config_defaults():
    cfg = LearnableHPConfig()
    assert cfg.phi_lr == 1e-3
    assert cfg.kl_weight == 0.1
    assert cfg.entropy_weight == 0.1
    assert cfg.min_entropy == 0.3
    assert cfg.reparam is False
