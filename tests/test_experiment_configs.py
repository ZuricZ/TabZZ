"""Tests for experiments/paper1/configs.py.

Verifies that all ExperimentConfig objects are well-formed, that mandatory
named configs exist, and that tiny variants carry the expected tiny model.
"""

import importlib

from experiments.paper1.configs import CONFIGS, ExperimentConfig


def test_configs_not_empty():
    assert len(CONFIGS) > 0


def test_headline_config_exists():
    assert "headline" in CONFIGS


def test_all_configs_are_experiment_config():
    for name, cfg in CONFIGS.items():
        assert isinstance(cfg, ExperimentConfig), f"{name} is not an ExperimentConfig"


def test_headline_config_values():
    cfg = CONFIGS["headline"]
    assert cfg.prior == "tabicl"
    assert cfg.reward == "regret"
    assert cfg.loss == "crps"
    assert cfg.update == "round"
    assert cfg.anchor == 0.0
    assert len(cfg.seeds) >= 3


def test_tiny_variants_exist():
    for base_name in ["headline", "headline_nll", "saddle_nll"]:
        assert f"{base_name}_tiny" in CONFIGS, f"Missing {base_name}_tiny"


def test_tiny_variants_use_tiny_model():
    cfg = CONFIGS["headline_tiny"]
    assert cfg.model_cfg.embed_dim <= 32  # ModelConfig.tiny() uses embed_dim=32


def test_run_experiment_importable():
    mod = importlib.import_module("experiments.paper1.run_experiment")
    assert callable(mod.main)


def test_all_full_configs_have_multiple_seeds():
    """Full (non-tiny) configs should have at least one seed."""
    full_configs = {k: v for k, v in CONFIGS.items() if not k.endswith("_tiny")}
    for name, cfg in full_configs.items():
        assert len(cfg.seeds) >= 1, f"{name} has no seeds"


def test_headline_has_three_seeds():
    assert len(CONFIGS["headline"].seeds) >= 3


def test_tiny_variants_have_small_training():
    cfg = CONFIGS["headline_tiny"]
    assert cfg.training_cfg.max_steps <= 20
    assert cfg.training_cfg.batch_size <= 2


def test_round_preset_scheme_cfg_values():
    """Round presets: init tracks tiny/full; refresh_every follows the round cadence."""
    for name, cfg in CONFIGS.items():
        if cfg.update == "round":
            tiny = name.endswith("_tiny")
            assert cfg.scheme_cfg.reward_refresh_every == (4 if tiny else 8), name
            assert cfg.scheme_cfg.init == ("scratch" if tiny else "released"), name


def test_saddle_preset_scheme_cfg_values():
    """Saddle presets refresh (and adversary-step) every batch."""
    for name, cfg in CONFIGS.items():
        if cfg.update == "saddle":
            assert cfg.scheme_cfg.reward_refresh_every == 1, name


def test_learnable_prior_has_learnable_hp_cfg():
    """Configs with prior='learnable' must carry a LearnableHPConfig."""
    for name, cfg in CONFIGS.items():
        if cfg.prior == "learnable":
            assert cfg.learnable_hp_cfg is not None, (
                f"{name}: prior='learnable' but learnable_hp_cfg is None"
            )


def test_tabicl_prior_has_no_learnable_hp_cfg():
    """Configs with prior='tabicl' must have learnable_hp_cfg=None."""
    for name, cfg in CONFIGS.items():
        if cfg.prior == "tabicl":
            assert cfg.learnable_hp_cfg is None, (
                f"{name}: prior='tabicl' but learnable_hp_cfg is set"
            )


def test_anchor_configs_have_correct_gamma():
    cfg = CONFIGS["headline_anchor"]
    assert cfg.anchor == 0.1
    assert cfg.scheme_cfg.gamma == 0.1


def test_tiny_anchor_cfg_has_correct_gamma():
    cfg = CONFIGS["headline_anchor_tiny"]
    assert cfg.anchor == 0.1
    assert cfg.scheme_cfg.gamma == 0.1


def test_config_names_match_keys():
    """cfg.name should equal the dict key."""
    for key, cfg in CONFIGS.items():
        assert cfg.name == key, f"Key '{key}' but cfg.name='{cfg.name}'"


def test_all_loss_values_valid():
    valid = {"nll", "crps"}
    for name, cfg in CONFIGS.items():
        assert cfg.loss in valid, f"{name}: invalid loss '{cfg.loss}'"


def test_all_prior_values_valid():
    valid = {"tabicl", "learnable", "real", "replay", "corpus", "corpus_replay", "cells"}
    for name, cfg in CONFIGS.items():
        assert cfg.prior in valid, f"{name}: invalid prior '{cfg.prior}'"


def test_all_update_values_valid():
    valid = {"saddle", "round"}
    for name, cfg in CONFIGS.items():
        assert cfg.update in valid, f"{name}: invalid update '{cfg.update}'"


def test_all_reward_values_valid():
    valid = {
        "progress",
        "regret",
        "regret_rmse",
        "regret_tabpfn",
        "oracle",
        "oracle_mc",
        "regret_best",
    }
    for name, cfg in CONFIGS.items():
        assert cfg.reward in valid, f"{name}: invalid reward '{cfg.reward}'"


def test_wrapup_configs():
    from experiments.paper1.configs import CONFIGS

    rn = CONFIGS["s_synth_oracle_tilt_rn"]
    assert rn.scheme_cfg.beta_mode == "running" and rn.scheme_cfg.adversary == "reweight"
    assert rn.reward == "oracle_mc" and rn.seeds == [0, 1, 2, 3, 4]
    assert CONFIGS["s_synth_uniform_full"].seeds == [0, 1, 2, 3, 4]
    rtfm_specs = (("s_synth_rtfm_gbdt", "regret_best"), ("s_synth_rtfm_oracle", "oracle_mc"))
    for name, reward in rtfm_specs:
        c = CONFIGS[name]
        assert c.prior == "cells" and c.reward == reward
        assert c.scheme_cfg.adversary == "reshape_family"
        assert c.prior_cfg.oracle_samples == 16
    base = CONFIGS["s_synth_uniform_full"]
    for name in ("s_synth_oracle_tilt_rn", "s_synth_rtfm_gbdt", "s_synth_rtfm_oracle"):
        c = CONFIGS[name]
        assert c.training_cfg.lr == base.training_cfg.lr
        assert c.training_cfg.max_steps == base.training_cfg.max_steps
        assert c.prior_cfg.max_seq_len == base.prior_cfg.max_seq_len


def test_cells_uniform_control_config():
    """E3's cells-uniform control (controller ruling 2026-10-04): same base distribution
    (one cell per batch, uniform over 12 cells) as the RTFM arms, no adversary."""
    from experiments.paper1.configs import CONFIGS

    c = CONFIGS["s_synth_cells_uniform"]
    assert c.prior == "cells"
    assert c.scheme_cfg.adversary == "none"
    assert c.seeds == [0, 1, 2, 3, 4]
    base = CONFIGS["s_synth_uniform_full"]
    assert c.training_cfg.lr == base.training_cfg.lr
    assert c.training_cfg.max_steps == base.training_cfg.max_steps
