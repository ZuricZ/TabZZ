import pytest

from experiments.paper1.configs import CONFIGS


@pytest.mark.parametrize("name", ["reshaping_on", "reshaping_off"])
def test_reshaping_configs_exist(name):
    cfg = CONFIGS[name]
    assert cfg.prior == "learnable"
    assert cfg.update == "saddle"
    assert cfg.loss == "crps"
    assert cfg.model_cfg.lora_rank == 0  # saddle = full model, no LoRA
    assert cfg.model_cfg.monotone_head is True  # D2 substrate
    assert CONFIGS[f"{name}_tiny"] is not None


def test_reshaping_on_updates_phi_off_frozen():
    assert CONFIGS["reshaping_on"].learnable_hp_cfg.phi_lr > 0.0
    assert CONFIGS["reshaping_off"].learnable_hp_cfg.phi_lr == 0.0
