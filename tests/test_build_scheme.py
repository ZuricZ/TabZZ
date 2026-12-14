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
        model=tiny_regression_model(),
        prior=prior or RegressionMockPrior(batch_size=4),
        loss_fn=loss_fn,
        baseline=OracleBaseline(loss_fn),
        lr=1e-3,
        learnable_hp_cfg=LearnableHPConfig(),
    )


def test_build_adversary_types():
    assert isinstance(_build("none").adversary, NoAdversary)
    assert isinstance(_build("reweight").adversary, ReweightAdversary)


def test_build_reshape_hp_uses_adam_without_weight_decay():
    """F11: φ optimizer is Adam with weight_decay=0 (KL already anchors φ to φ0)."""
    from tabzz.config.base import PriorConfig
    from tabzz.priors.learnable_hp_prior import LearnableHPPrior

    prior_cfg = PriorConfig(task="regression", batch_size=2, max_seq_len=32)
    prior = LearnableHPPrior(LearnableHPConfig(), prior_cfg)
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
    # s_synth_oracle_tilt_rn(_tiny) intentionally opts into beta_mode="running"
    # (E2, wrap-up), the fixed calibrated beta + EMA normalizer tilt.
    for name, c in CONFIGS.items():
        if name.removesuffix("_tiny") == "s_synth_oracle_tilt_rn":
            assert c.scheme_cfg.beta_mode == "running", name
        else:
            assert c.scheme_cfg.beta_mode == "ess", name  # F4


def test_gate_configs_exist():
    g1, g2 = CONFIGS["g1_released_lr0"], CONFIGS["g2_uniform_full"]
    assert g1.training_cfg.lr == 0.0 and g1.scheme_cfg.adversary == "none"
    assert g2.scheme_cfg.anchor == "l2sp" and g2.model_cfg.lora_rank == 0


def test_gate_g1_lora_variant_matches_g1_except_lora():
    """I2: g1_released_lr0_lora exercises the decoder LoRA wrap. B is
    zero-initialized, so at lr=0 it must reproduce the released model, same
    as the non-LoRA g1 gate.
    """
    g1, g1_lora = CONFIGS["g1_released_lr0"], CONFIGS["g1_released_lr0_lora"]
    assert g1_lora.model_cfg.lora_rank == 16
    assert g1_lora.model_cfg.trainable == "auto"
    assert g1_lora.training_cfg.lr == 0.0
    assert g1_lora.scheme_cfg.adversary == "none"
    assert g1_lora.prior == g1.prior
    assert g1_lora.reward == g1.reward
    assert g1_lora.loss == g1.loss
    assert g1_lora.update == g1.update
    assert g1_lora.anchor == g1.anchor
    assert g1_lora.seeds == g1.seeds
    assert g1_lora.training_cfg.max_steps == g1.training_cfg.max_steps


def test_released_init_decoupled_from_update():
    """init comes from scheme_cfg, not from update== 'round'."""
    for c in CONFIGS.values():
        if c.name.endswith("_tiny"):
            assert c.scheme_cfg.init == "scratch"
        assert c.model_cfg.pretrained == (c.scheme_cfg.init == "released")


def test_gate_tiny_variant_stays_a_smoke_run():
    """g2's max_steps=2000 override must not leak into the _tiny smoke variant."""
    assert CONFIGS["g2_uniform_full"].training_cfg.max_steps == 2000
    assert CONFIGS["g2_uniform_full_tiny"].training_cfg.max_steps == 20


def test_reshape_hp_rejects_non_learnable_prior():
    """adversary='reshape_hp' needs a prior with .phi; a plain prior must raise."""
    with pytest.raises(ValueError):
        _build("reshape_hp", prior=RegressionMockPrior(batch_size=4))


def test_reshape_hp_rejects_missing_learnable_hp_cfg():
    """adversary='reshape_hp' needs learnable_hp_cfg even with a real LearnableHPPrior."""
    from tabzz.config.base import PriorConfig
    from tabzz.priors.learnable_hp_prior import LearnableHPPrior

    prior_cfg = PriorConfig(task="regression", batch_size=2, max_seq_len=32)
    prior = LearnableHPPrior(LearnableHPConfig(), prior_cfg)
    loss_fn = make_loss("crps", num_quantiles=999)
    with pytest.raises(ValueError):
        build_scheme(
            SchemeConfig(init="scratch", adversary="reshape_hp"),
            model=tiny_regression_model(),
            prior=prior,
            loss_fn=loss_fn,
            baseline=OracleBaseline(loss_fn),
            lr=1e-3,
            learnable_hp_cfg=None,
        )


def test_reshape_family_rejects_non_family_mixture_prior():
    """adversary='reshape_family' needs a FamilyMixturePrior; a plain prior must raise."""
    with pytest.raises(ValueError):
        _build("reshape_family")


def test_anchor_l2sp_and_distill_build_the_right_anchor_type():
    from tabzz.training.scheme.anchors import DistillAnchor, L2SPAnchor

    assert isinstance(_build("none", anchor="l2sp", gamma=0.1).anchor, L2SPAnchor)
    assert isinstance(_build("none", anchor="distill", gamma=0.1).anchor, DistillAnchor)


def test_baseline_none_uses_raw_loss_reward():
    from tabzz.priors.rewards import RawLossReward

    loss_fn = make_loss("crps", num_quantiles=999)
    s = build_scheme(
        SchemeConfig(init="scratch", adversary="none"),
        model=tiny_regression_model(),
        prior=RegressionMockPrior(batch_size=4),
        loss_fn=loss_fn,
        baseline=None,
        lr=1e-3,
    )
    assert isinstance(s.reward, RawLossReward)


def test_headline_rmse_reward_scores_model_side_with_rmse_metric():
    """The old _run_round scored the model side with RMSEMetric when
    baseline.metric == 'rmse' (headline_rmse / regret_rmse); build_scheme must
    reproduce this, training loss stays CRPS, only the reward's scorer changes.
    """
    from tabzz.losses.rmse import RMSEMetric
    from tabzz.priors.baselines import make_baseline
    from tabzz.priors.rewards import RegretReward

    cfg = CONFIGS["headline_rmse_tiny"]
    loss_fn = make_loss(cfg.loss, num_quantiles=cfg.model_cfg.num_quantiles)
    # Construction only (no CatBoost/HistGBR fit happens until the baseline is
    # called), so this is cheap even though RegretBaseline is normally heavy.
    baseline = make_baseline(cfg.reward, loss_fn)
    assert baseline.metric == "rmse"
    s = build_scheme(
        cfg.scheme_cfg,
        model=tiny_regression_model(),
        prior=RegressionMockPrior(batch_size=4),
        loss_fn=loss_fn,
        baseline=baseline,
        lr=1e-3,
        learnable_hp_cfg=cfg.learnable_hp_cfg,
    )
    assert isinstance(s.reward, RegretReward)
    assert isinstance(s.reward.loss_fn, RMSEMetric)
    assert s.loss_fn is loss_fn  # training still backprops CRPS, not RMSE


def test_g2_long_validates_on_held_out_tasks_with_early_stopping():
    from experiments.paper1.configs import CONFIGS

    c = CONFIGS["g2_long"]
    assert c.prior == "real"
    assert (c.prior_cfg.max_seq_len, c.prior_cfg.batch_size) == (1024, 4)
    tc = c.training_cfg
    assert (tc.lr, tc.val_every, tc.val_seq_len, tc.patience) == (1e-5, 100, 1024, 5)
    assert CONFIGS["g2_uniform_full"].training_cfg.val_every == 0  # running sweep unchanged


def test_g2_replay_lora_trains_lora_on_mixed_batches():
    from experiments.paper1.configs import CONFIGS

    c = CONFIGS["g2_replay_lora"]
    assert c.prior == "replay" and c.prior_cfg.synthetic_frac == 0.5
    assert (c.model_cfg.lora_rank, c.model_cfg.trainable) == (16, "lora")
    assert c.scheme_cfg.data == "real" and c.scheme_cfg.adversary == "none"
    tc = c.training_cfg
    assert (tc.lr, tc.val_every, tc.val_seq_len, tc.patience) == (1e-4, 100, 1024, 5)


def test_corpus_presets_read_the_kept_corpus_tasks(tmp_path):
    import pandas as pd

    from experiments.paper1.configs import CONFIGS
    from experiments.paper1.run_experiment import corpus_task_ids

    assert CONFIGS["g2_corpus_replay_lora"].prior == "corpus_replay"
    full = CONFIGS["g2_corpus_full"]
    assert (full.prior, full.prior_cfg.batch_size) == ("corpus", 1)
    assert full.model_cfg.trainable == "full"
    assert (full.scheme_cfg.anchor, full.scheme_cfg.gamma) == ("l2sp", 0.003)
    csv = tmp_path / "c.csv"
    pd.DataFrame({"tid": [3, 5, 7], "keep": [True, False, True]}).to_csv(csv, index=False)
    assert corpus_task_ids(str(csv)) == [3, 7]


def test_tilt_arm_differs_from_uniform_arm_only_in_weighting():
    """The IW ablation is clean only if nothing but the reward/adversary changes."""
    import dataclasses

    from experiments.paper1.configs import CONFIGS

    on, off = CONFIGS["g3_corpus_tilt_lora"], CONFIGS["g2_corpus_replay_lora"]
    assert (on.reward, on.scheme_cfg.adversary) == ("regret", "reweight")
    assert (off.reward, off.scheme_cfg.adversary) == ("oracle", "none")
    assert on.model_cfg == off.model_cfg and on.prior_cfg == off.prior_cfg
    assert on.training_cfg == off.training_cfg and on.prior == off.prior
    diff = {
        f.name
        for f in dataclasses.fields(on.scheme_cfg)
        if getattr(on.scheme_cfg, f.name) != getattr(off.scheme_cfg, f.name)
    }
    assert diff == {"adversary"}
    assert on.scheme_cfg.cross_fit and off.scheme_cfg.cross_fit


def test_milder_tilt_arms_differ_from_tilt_arm_only_in_ess_target():
    """The ESS 0.8 / 0.9 arms change the β solver's target and nothing else."""
    import dataclasses

    from experiments.paper1.configs import CONFIGS

    base = CONFIGS["g3_corpus_tilt_lora"]
    for name, frac in (("g3_corpus_tilt_lora_ess08", 0.8), ("g3_corpus_tilt_lora_ess09", 0.9)):
        arm = CONFIGS[name]
        assert arm.scheme_cfg.ess_target_frac == frac
        assert (arm.model_cfg, arm.prior_cfg, arm.training_cfg) == (
            base.model_cfg,
            base.prior_cfg,
            base.training_cfg,
        )
        assert (arm.prior, arm.reward) == (base.prior, base.reward)
        diff = {
            f.name
            for f in dataclasses.fields(arm.scheme_cfg)
            if getattr(arm.scheme_cfg, f.name) != getattr(base.scheme_cfg, f.name)
        }
        assert diff == {"ess_target_frac"}


def test_synthetic_arms_differ_only_in_reward_and_adversary():
    """Synthetic oracle-tilt ablation (design 2026-09-27): identical data and recipe."""
    import dataclasses

    from experiments.paper1.configs import CONFIGS

    on, off = CONFIGS["s_synth_oracle_tilt_full"], CONFIGS["s_synth_uniform_full"]
    assert (on.reward, on.scheme_cfg.adversary) == ("oracle_mc", "reweight")
    assert (off.reward, off.scheme_cfg.adversary) == ("oracle", "none")
    assert on.prior == off.prior == "tabicl"
    assert on.prior_cfg == off.prior_cfg and on.prior_cfg.oracle_samples == 16
    assert on.model_cfg == off.model_cfg and on.model_cfg.trainable == "full"
    assert on.training_cfg == off.training_cfg
    assert (on.scheme_cfg.anchor, on.scheme_cfg.gamma) == ("l2sp", 0.003)
    diff = {
        f.name
        for f in dataclasses.fields(on.scheme_cfg)
        if getattr(on.scheme_cfg, f.name) != getattr(off.scheme_cfg, f.name)
    }
    assert diff == {"adversary"}
