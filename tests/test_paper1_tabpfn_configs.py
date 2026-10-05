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
    assert CONFIGS["tabpfn_real_uniform"].scheme_cfg.adversary == "none"
    assert CONFIGS["tabpfn_real_tilt"].scheme_cfg.adversary == "reweight"


def test_real_prior_field():
    assert CONFIGS["tabpfn_real_tilt"].prior == "real"
    assert CONFIGS["tabpfn_synth_tilt"].prior == "tabicl"
