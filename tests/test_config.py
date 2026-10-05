from tabzz.config.base import ModelConfig, PriorConfig, TrainingConfig


def test_training_config_defaults():
    cfg = TrainingConfig()
    assert cfg.seed == 42
    assert cfg.max_steps > 0
    assert cfg.batch_size > 0


def test_tiny_model_config():
    cfg = ModelConfig.tiny()
    assert cfg.embed_dim == 32
    assert cfg.icl_num_blocks <= 4


def test_prior_config_task_default_and_override():
    assert PriorConfig().task == "classification"
    assert PriorConfig(task="regression").task == "regression"
