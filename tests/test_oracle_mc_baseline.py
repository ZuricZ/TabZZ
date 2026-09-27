"""Cause-conditional oracle reference: fair ensemble CRPS of the generator's re-draws."""

import pytest
import torch
from torch.distributions import Normal

from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.losses.crps import crps_ensemble
from tabzz.losses.registry import make_loss
from tabzz.priors.baselines import OracleMCBaseline, make_baseline

_T, _N_CTX = 264, 8


def _batch(y_oracle: torch.Tensor | None, y: torch.Tensor) -> SyntheticBatch:
    B = y.shape[0]
    return SyntheticBatch(
        X=torch.zeros(B, _T, 2),
        y=y,
        d=torch.full((B,), 2),
        seq_lens=torch.full((B,), _T),
        train_sizes=torch.full((B,), _N_CTX),
        task="regression",
        y_oracle=y_oracle,
    )


def test_scores_test_rows_with_fair_crps():
    torch.manual_seed(0)
    y, ens = torch.randn(2, _T), torch.randn(2, _T, 16)
    ref = OracleMCBaseline(make_loss("crps", num_quantiles=999))(_batch(ens, y))
    expected = crps_ensemble(ens[:, _N_CTX:], y[:, _N_CTX:]).mean(-1)
    assert torch.allclose(ref, expected)


def test_invalid_when_oracle_draws_non_finite():
    torch.manual_seed(0)
    y, ens = torch.randn(2, _T), torch.randn(2, _T, 16)
    ens[1, -1, 0] = float("nan")
    base = OracleMCBaseline(make_loss("crps", num_quantiles=999))
    ref = base(_batch(ens, y))
    assert base.last_valid.tolist() == [True, False]
    assert torch.isfinite(ref).all() and float(ref[1]) == 0.0


def test_raises_without_oracle_draws():
    base = OracleMCBaseline(make_loss("crps", num_quantiles=999))
    with pytest.raises(ValueError, match="oracle_samples"):
        base(_batch(None, torch.randn(1, _T)))


def test_regret_is_near_zero_for_the_true_law_and_large_for_a_bad_point():
    torch.manual_seed(0)
    loss_fn = make_loss("crps", num_quantiles=999)
    y = torch.randn(1, _T)
    batch = _batch(torch.randn(1, _T, 4000), y)
    ref = OracleMCBaseline(loss_fn)(batch)
    tau = torch.linspace(0.0, 1.0, 1001)[1:-1]
    true_q = Normal(0.0, 1.0).icdf(tau).expand(1, _T - _N_CTX, -1)
    point_q = torch.full((1, _T - _N_CTX, 999), 3.0)
    assert abs(float(loss_fn(true_q, batch) - ref)) < 0.02
    assert float(loss_fn(point_q, batch) - ref) > 0.5


def test_factory_builds_it():
    assert isinstance(
        make_baseline("oracle_mc", make_loss("crps", num_quantiles=999)), OracleMCBaseline
    )
