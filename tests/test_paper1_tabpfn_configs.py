import pytest

from experiments.paper1.configs import CONFIGS


@pytest.mark.parametrize(
    "name",
    [
        "tabpfn_synth_tilt",
        "tabpfn_synth_uniform",
        "tabpfn_real_tilt",
        "tabpfn_real_uniform",
    ],
)
def test_tabpfn_configs_exist(name):
    cfg = CONFIGS[name]
    assert cfg.reward == "regret_tabpfn"
    assert cfg.update == "round"
    assert CONFIGS[f"{name}_tiny"] is not None


def test_uniform_beta_zero_tilt_beta_one():
    assert CONFIGS["tabpfn_real_uniform"].round_cfg.beta == 0.0
    assert CONFIGS["tabpfn_real_tilt"].round_cfg.beta == 1.0


def test_real_prior_field():
    assert CONFIGS["tabpfn_real_tilt"].prior == "real"
    assert CONFIGS["tabpfn_synth_tilt"].prior == "tabicl"
