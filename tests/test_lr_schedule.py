"""Tests for the warmup + cosine/WSD lr schedule (TrainingConfig.warmup_steps
was defined but unused; this wires it through build_scheme/TrainingScheme)."""

import pytest
import torch

from experiments.paper1.configs import CONFIGS
from tabzz.config.base import SchemeConfig, TrainingConfig
from tabzz.losses.registry import make_loss
from tabzz.priors.baselines import OracleBaseline
from tabzz.training.lr_schedule import lr_multiplier
from tabzz.training.scheme import build_scheme
from tests.helpers import RegressionMockPrior, tiny_regression_model

# ---------------------------------------------------------------------------
# TrainingConfig
# ---------------------------------------------------------------------------


def test_training_config_lr_schedule_defaults():
    cfg = TrainingConfig()
    assert cfg.lr_schedule == "constant"
    assert cfg.min_lr_frac == 0.0
    assert cfg.decay_frac == 0.2


def test_training_config_invalid_lr_schedule_raises():
    with pytest.raises(ValueError):
        TrainingConfig(lr_schedule="bogus")


# ---------------------------------------------------------------------------
# lr_multiplier
# ---------------------------------------------------------------------------


def test_warmup_endpoints():
    kw = dict(total=100, warmup=10, min_frac=0.0, decay_frac=0.2)
    assert lr_multiplier(0, schedule="cosine", **kw) == pytest.approx(1 / 10)
    assert lr_multiplier(9, schedule="cosine", **kw) == pytest.approx(1.0)


def test_cosine_midpoint_and_end():
    kw = dict(total=100, warmup=0, decay_frac=0.2)
    assert lr_multiplier(50, schedule="cosine", min_frac=0.1, **kw) == pytest.approx(
        0.1 + (1 - 0.1) / 2
    )
    assert lr_multiplier(100, schedule="cosine", min_frac=0.05, **kw) == pytest.approx(0.05)


def test_wsd_flat_then_decays_to_min_frac():
    kw = dict(total=100, warmup=0, min_frac=0.1, decay_frac=0.2)
    assert lr_multiplier(0, schedule="wsd", **kw) == pytest.approx(1.0)
    assert lr_multiplier(79, schedule="wsd", **kw) == pytest.approx(1.0)
    assert lr_multiplier(100, schedule="wsd", **kw) == pytest.approx(0.1)


def test_constant_is_always_one():
    kw = dict(total=10, warmup=5, min_frac=0.3, decay_frac=0.5)
    assert lr_multiplier(0, schedule="constant", **kw) == 1.0
    assert lr_multiplier(1000, schedule="constant", **kw) == 1.0


def test_past_total_stays_at_min_frac():
    assert lr_multiplier(
        150, total=100, warmup=0, schedule="cosine", min_frac=0.05, decay_frac=0.2
    ) == pytest.approx(0.05)
    assert lr_multiplier(
        150, total=100, warmup=0, schedule="wsd", min_frac=0.05, decay_frac=0.2
    ) == pytest.approx(0.05)


def test_invalid_schedule_raises():
    with pytest.raises(ValueError):
        lr_multiplier(0, total=10, warmup=0, schedule="bogus", min_frac=0.0, decay_frac=0.2)


# ---------------------------------------------------------------------------
# Integration: build_scheme / TrainingScheme wiring
# ---------------------------------------------------------------------------


def _build(loss_fn, **kw):
    return build_scheme(
        SchemeConfig(init="scratch", adversary="none"),
        model=tiny_regression_model(),
        prior=RegressionMockPrior(batch_size=4),
        loss_fn=loss_fn,
        baseline=OracleBaseline(loss_fn),
        lr=1e-3,
        **kw,
    )


def test_cosine_schedule_lr_rises_then_falls():
    loss_fn = make_loss("crps", num_quantiles=999)
    scheme = _build(loss_fn, max_steps=6, lr_schedule="cosine", warmup_steps=2)
    g = torch.Generator().manual_seed(0)
    lrs = []
    for _ in range(6):
        metrics = scheme.step(g)
        assert "lr" in metrics
        lrs.append(metrics["lr"])  # the lr actually used for this step
    lrs.append(scheme.optimizer.param_groups[0]["lr"])  # lr after the final decay

    peak_idx = lrs.index(max(lrs))
    assert peak_idx > 0, f"lr never rose above its warmup start: {lrs}"
    assert lrs[0] < lrs[peak_idx]
    for a, b in zip(lrs[peak_idx:], lrs[peak_idx + 1 :], strict=False):
        assert a >= b - 1e-9, f"lr rose again after the peak: {lrs}"
    assert lrs[-1] <= 0.0 * 1e-3 + 1e-12


def test_constant_schedule_keeps_lr_at_peak():
    loss_fn = make_loss("crps", num_quantiles=999)
    scheme = _build(loss_fn)
    g = torch.Generator().manual_seed(0)
    for _ in range(4):
        metrics = scheme.step(g)
        assert metrics["lr"] == pytest.approx(1e-3)


# ---------------------------------------------------------------------------
# Config presets
# ---------------------------------------------------------------------------


def test_g2_uniform_full_uses_cosine_with_warmup_100():
    cfg = CONFIGS["g2_uniform_full"]
    assert cfg.training_cfg.lr_schedule == "cosine"
    assert cfg.training_cfg.warmup_steps == 100


def test_other_presets_stay_constant():
    for name, cfg in CONFIGS.items():
        if name.startswith("g1_") or name == "g1_released_lr0_tiny":
            assert cfg.training_cfg.lr_schedule == "constant", name
        scheduled = (
            "g2_uniform_full",
            "g2_long",
            "g2_replay_lora",
            "g2_corpus",
            "g3_corpus",
            "s_synth",
        )
        if not name.startswith(scheduled):
            assert cfg.training_cfg.lr_schedule == "constant", name
