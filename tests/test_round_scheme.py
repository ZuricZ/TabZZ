import pytest
import torch

from tabzz.adapters.tabicl_model import TabICLModel
from tabzz.adapters.tabicl_prior import TabICLPrior
from tabzz.config.base import ModelConfig, PriorConfig, RoundConfig
from tabzz.losses.nll import NLLLoss
from tabzz.priors.baselines import ProgressBaseline
from tabzz.priors.tilted_prior import TiltedPrior
from tabzz.training.scheme import RoundBasedScheme
from tabzz.utils.seed import set_seed


def _make_round_scheme(round_cfg=None):
    set_seed(0)
    device = "cpu"
    cfg = ModelConfig.tiny()
    model = TabICLModel(cfg, device=device)
    prior = TabICLPrior(PriorConfig(batch_size=4, max_features=8, max_seq_len=64), device=device)
    loss_fn = NLLLoss()
    baseline = ProgressBaseline()
    tilted = TiltedPrior(prior, model, baseline, loss_fn, beta=0.0)
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=1e-3)
    if round_cfg is None:
        round_cfg = RoundConfig(rounds=1, steps_per_round=2, beta=0.0, gamma=0.0)
    return RoundBasedScheme(model, tilted, loss_fn, baseline, optimizer, round_cfg)


def test_round_scheme_run_round_returns_metrics():
    scheme = _make_round_scheme()
    g = torch.Generator()
    g.manual_seed(0)
    metrics = scheme.run_round(g)
    assert set(["loss", "mean_excess", "beta", "ess_frac"]).issubset(metrics)
    assert isinstance(metrics["loss"], float)


def test_round_scheme_loss_finite():
    scheme = _make_round_scheme()
    g = torch.Generator()
    g.manual_seed(1)
    metrics = scheme.run_round(g)
    assert torch.isfinite(torch.tensor(metrics["loss"]))


def test_round_scheme_multiple_rounds():
    scheme = _make_round_scheme(RoundConfig(rounds=3, steps_per_round=2, beta=0.0, gamma=0.0))
    g = torch.Generator()
    g.manual_seed(2)
    for _ in range(3):
        metrics = scheme.run_round(g)
    assert metrics["loss"] > 0


@pytest.mark.slow
def test_round_scheme_ess_mode():
    round_cfg = RoundConfig(
        rounds=1, steps_per_round=2, beta=1.0, beta_mode="ess", ess_target_frac=0.5
    )
    scheme = _make_round_scheme(round_cfg)
    g = torch.Generator()
    g.manual_seed(3)
    metrics = scheme.run_round(g)
    assert metrics["ess_frac"] > 0 and metrics["ess_frac"] <= 1.0


def test_round_scheme_samples_once_per_round():
    """Frozen regret: the batch is sampled once and reused across the round's
    steps. Resampling each step would apply the frozen per-dataset weights to
    unrelated fresh datasets (slots don't correspond)."""
    scheme = _make_round_scheme(RoundConfig(rounds=1, steps_per_round=5, beta=0.0, gamma=0.0))
    base = scheme.tilted_prior.base
    calls = {"n": 0}
    orig = base.sample

    def counting_sample(*a, **k):
        calls["n"] += 1
        return orig(*a, **k)

    base.sample = counting_sample
    g = torch.Generator()
    g.manual_seed(0)
    scheme.run_round(g)
    assert calls["n"] == 1, f"expected 1 sample/round (frozen batch), got {calls['n']}"


def test_round_scheme_beta_zero_uniform_weights():
    """beta=0 gives uniform SNIS weights => ess_frac == 1.0."""
    set_seed(0)
    device = "cpu"
    model = TabICLModel(ModelConfig.tiny(), device=device)
    prior = TabICLPrior(PriorConfig(batch_size=4, max_features=8, max_seq_len=64), device=device)
    loss_fn = NLLLoss()
    baseline = ProgressBaseline()
    tilted = TiltedPrior(prior, model, baseline, loss_fn, beta=0.0)
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=0.0)  # lr=0: no param change
    scheme = RoundBasedScheme(
        model,
        tilted,
        loss_fn,
        baseline,
        opt,
        RoundConfig(rounds=1, steps_per_round=1, beta=0.0, gamma=0.0),
    )
    g = torch.Generator()
    g.manual_seed(42)
    metrics = scheme.run_round(g)
    # With beta=0 and uniform weights, ess_frac should be 1.0
    assert abs(metrics["ess_frac"] - 1.0) < 1e-4
