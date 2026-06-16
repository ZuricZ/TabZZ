"""Tests for D1×D2 composability — ScoringRule guard and make_baseline factory."""

import pytest
import torch

from tabzz.interfaces.scoring import ScoringRule
from tabzz.losses.crps import CRPSLoss
from tabzz.losses.nll import NLLLoss
from tabzz.priors.baselines import (
    OracleBaseline,
    ProgressBaseline,
    RegretBaseline,
    SklearnBaseline,
    SurrogateBaseline,
    make_baseline,
)


# ---------------------------------------------------------------------------
# ScoringRule protocol conformance
# ---------------------------------------------------------------------------

def test_crps_is_scoring_rule():
    assert isinstance(CRPSLoss(), ScoringRule)
    assert CRPSLoss.is_strictly_proper is True


def test_nll_is_scoring_rule():
    assert isinstance(NLLLoss(), ScoringRule)
    assert NLLLoss.is_strictly_proper is True


# ---------------------------------------------------------------------------
# requires_proper_loss flag
# ---------------------------------------------------------------------------

def test_progress_baseline_does_not_require_proper_loss():
    assert ProgressBaseline().requires_proper_loss is False


def test_surrogate_baseline_does_not_require_proper_loss():
    assert SurrogateBaseline().requires_proper_loss is False


def test_oracle_baseline_requires_proper_loss():
    loss = CRPSLoss()
    assert OracleBaseline(loss).requires_proper_loss is True


def test_regret_baseline_requires_proper_loss():
    loss = CRPSLoss()
    assert RegretBaseline(loss).requires_proper_loss is True


# ---------------------------------------------------------------------------
# make_baseline factory
# ---------------------------------------------------------------------------

def test_make_baseline_progress():
    b = make_baseline("progress")
    assert isinstance(b, ProgressBaseline)


def test_make_baseline_surrogate():
    b = make_baseline("surrogate")
    assert isinstance(b, SklearnBaseline)


def test_make_baseline_regret_with_crps():
    loss = CRPSLoss()
    b = make_baseline("regret", loss)
    assert isinstance(b, RegretBaseline)


def test_make_baseline_oracle_with_crps():
    loss = CRPSLoss()
    b = make_baseline("oracle", loss)
    assert isinstance(b, OracleBaseline)


def test_make_baseline_regret_without_loss_raises():
    with pytest.raises(ValueError, match="requires loss_fn"):
        make_baseline("regret")


def test_make_baseline_oracle_without_loss_raises():
    with pytest.raises(ValueError, match="requires loss_fn"):
        make_baseline("oracle")


def test_make_baseline_unknown_raises():
    with pytest.raises(ValueError, match="Unknown baseline"):
        make_baseline("knn_fancy")


# ---------------------------------------------------------------------------
# TiltedPrior composability guard
# ---------------------------------------------------------------------------

def _make_tiny_batch():
    from tabzz.interfaces.dataset import SyntheticBatch
    B, T, H = 2, 16, 5
    return SyntheticBatch(
        X=torch.randn(B, T, H),
        y=torch.rand(B, T),
        d=torch.full((B,), H, dtype=torch.long),
        seq_lens=torch.full((B,), T, dtype=torch.long),
        train_sizes=torch.full((B,), 10, dtype=torch.long),
        task="regression",
    )


def _make_prior_and_model():
    from tabzz.adapters.tabicl_model import TabICLModel
    from tabzz.adapters.tabicl_prior import TabICLPrior
    from tabzz.config.base import ModelConfig, PriorConfig

    cfg = ModelConfig.tiny()
    cfg.task = "regression"
    model = TabICLModel(cfg, device="cpu")
    prior = TabICLPrior(
        PriorConfig(batch_size=2, max_features=5, max_seq_len=16), device="cpu"
    )
    return model, prior


def test_tilted_prior_regret_baseline_with_crps_ok():
    from tabzz.priors.tilted_prior import TiltedPrior

    model, prior = _make_prior_and_model()
    loss = CRPSLoss()
    baseline = RegretBaseline(loss)
    tp = TiltedPrior(prior, model, baseline, loss, beta=0.0)
    assert tp is not None


def test_tilted_prior_oracle_baseline_with_crps_ok():
    from tabzz.priors.tilted_prior import TiltedPrior

    model, prior = _make_prior_and_model()
    loss = CRPSLoss()
    baseline = OracleBaseline(loss)
    tp = TiltedPrior(prior, model, baseline, loss, beta=0.0)
    assert tp is not None


class _FakeNonProperLoss:
    """Stub loss that is NOT a ScoringRule (no is_strictly_proper)."""
    def __call__(self, prediction, batch):
        return torch.zeros(prediction.shape[0])


def test_tilted_prior_regret_baseline_with_non_proper_loss_raises():
    from tabzz.priors.tilted_prior import TiltedPrior

    model, prior = _make_prior_and_model()
    non_proper = _FakeNonProperLoss()
    baseline = RegretBaseline(CRPSLoss())  # baseline itself is fine
    with pytest.raises(TypeError, match="strictly proper scoring rule"):
        TiltedPrior(prior, model, baseline, non_proper, beta=0.0)


def test_tilted_prior_progress_baseline_with_non_proper_loss_ok():
    """ProgressBaseline doesn't require a proper loss — no guard fires."""
    from tabzz.priors.tilted_prior import TiltedPrior

    model, prior = _make_prior_and_model()
    non_proper = _FakeNonProperLoss()
    baseline = ProgressBaseline()
    tp = TiltedPrior(prior, model, baseline, non_proper, beta=0.0)
    assert tp is not None


def test_tilted_prior_nll_with_oracle_ok():
    """NLL is a strictly proper scoring rule → OracleBaseline + NLL is valid."""
    from tabzz.priors.tilted_prior import TiltedPrior
    from tabzz.adapters.tabicl_model import TabICLModel
    from tabzz.adapters.tabicl_prior import TabICLPrior
    from tabzz.config.base import ModelConfig, PriorConfig

    cfg = ModelConfig.tiny()
    model = TabICLModel(cfg, device="cpu")
    prior = TabICLPrior(
        PriorConfig(batch_size=2, max_features=5, max_seq_len=16), device="cpu"
    )
    loss = NLLLoss()
    baseline = OracleBaseline(loss)
    tp = TiltedPrior(prior, model, baseline, loss, beta=0.0)
    assert tp is not None
