import pytest
import torch

from experiments.paper1.configs import CONFIGS
from tabzz.config.base import LearnableHPConfig, SchemeConfig
from tabzz.losses.registry import make_loss
from tabzz.priors.baselines import OracleBaseline
from tabzz.training.scheme import build_scheme
from tabzz.training.scheme.adversaries import NoAdversary, ReinforceHPAdversary, ReweightAdversary
from tests.helpers import RegressionMockPrior, tiny_regression_model


def _build(adversary, prior=None, **kw):
    loss_fn = make_loss("crps", num_quantiles=999)
    return build_scheme(
        SchemeConfig(init="scratch", adversary=adversary, **kw),
        model=tiny_regression_model(), prior=prior or RegressionMockPrior(batch_size=4),
        loss_fn=loss_fn, baseline=OracleBaseline(loss_fn), lr=1e-3,
        learnable_hp_cfg=LearnableHPConfig(),
    )


def test_build_adversary_types():
    assert isinstance(_build("none").adversary, NoAdversary)
    assert isinstance(_build("reweight").adversary, ReweightAdversary)


def test_build_reshape_hp_uses_adam_without_weight_decay():
    """F11: φ optimizer is Adam with weight_decay=0 (KL already anchors φ to φ0)."""
    from tabzz.config.base import PriorConfig
    from tabzz.priors.learnable_hp_prior import LearnableHPPrior

    prior = LearnableHPPrior(LearnableHPConfig(), PriorConfig(task="regression", batch_size=2, max_seq_len=32))
    s = _build("reshape_hp", prior=prior)
    assert isinstance(s.adversary, ReinforceHPAdversary)
    opt = s.adversary.phi_optimizer
    assert type(opt) is torch.optim.Adam and opt.param_groups[0]["weight_decay"] == 0.0


def test_uniform_is_uniform():
    s = _build("none")
    s.step(torch.Generator().manual_seed(0))
    assert s._last.weights.allclose(torch.full((4,), 0.25))


def test_presets_map_old_update_flags():
    assert CONFIGS["headline"].scheme_cfg.adversary == "reweight"
    assert CONFIGS["headline"].scheme_cfg.init == "released"
    assert CONFIGS["uniform_control"].scheme_cfg.adversary == "none"
    assert CONFIGS["reshaping_on"].scheme_cfg.adversary == "reshape_hp"
    assert CONFIGS["reshaping_on"].scheme_cfg.init == "scratch"
    assert CONFIGS["headline_saddle"].scheme_cfg.adversary == "reweight"
    assert CONFIGS["headline_anchor"].scheme_cfg.anchor == "distill"
    assert CONFIGS["tabpfn_real_tilt"].scheme_cfg.data == "real"
    assert "learnable_crps" not in CONFIGS  # dead config removed (F0)
    for name, c in CONFIGS.items():
        assert c.scheme_cfg.beta_mode == "ess", name  # F4


def test_gate_configs_exist():
    g1, g2 = CONFIGS["g1_released_lr0"], CONFIGS["g2_uniform_full"]
    assert g1.training_cfg.lr == 0.0 and g1.scheme_cfg.adversary == "none"
    assert g2.scheme_cfg.anchor == "l2sp" and g2.model_cfg.lora_rank == 0


def test_released_init_decoupled_from_update():
    """init comes from scheme_cfg, not from update== 'round'."""
    for c in CONFIGS.values():
        if c.name.endswith("_tiny"):
            assert c.scheme_cfg.init == "scratch"
        assert c.model_cfg.pretrained == (c.scheme_cfg.init == "released")
