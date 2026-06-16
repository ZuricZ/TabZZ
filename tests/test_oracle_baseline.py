"""Tests for OracleBaseline.

OracleBaseline wraps a ScoringRule and returns the oracle floor (best
achievable score) per dataset by scoring a perfect point-mass prediction
at the true test targets.
"""

import torch
import pytest

from tabzz.priors.baselines import Baseline, OracleBaseline
from tabzz.losses.crps import CRPSLoss, crps_from_quantiles
from tabzz.interfaces.dataset import SyntheticBatch


def _make_regression_batch(B: int = 3, train_n: int = 10, test_n: int = 5, H: int = 4):
    """Build a SyntheticBatch suitable for regression tasks."""
    T = train_n + test_n
    return SyntheticBatch(
        X=torch.randn(B, T, H),
        y=torch.randn(B, T),
        d=torch.full((B,), H, dtype=torch.long),
        seq_lens=torch.full((B,), T, dtype=torch.long),
        train_sizes=torch.full((B,), train_n, dtype=torch.long),
        task="regression",
    )


# ---------------------------------------------------------------------------
# Structural tests
# ---------------------------------------------------------------------------

def test_oracle_baseline_is_baseline_subclass():
    loss = CRPSLoss(num_quantiles=9)
    oracle = OracleBaseline(scoring_rule=loss)
    assert isinstance(oracle, Baseline)


def test_oracle_baseline_output_shape():
    B = 3
    loss = CRPSLoss(num_quantiles=9)
    oracle = OracleBaseline(scoring_rule=loss)
    batch = _make_regression_batch(B=B)
    result = oracle(batch)
    assert result.shape == (B,)


def test_oracle_baseline_no_grad():
    loss = CRPSLoss(num_quantiles=9)
    oracle = OracleBaseline(scoring_rule=loss)
    result = oracle(_make_regression_batch())
    assert not result.requires_grad


def test_oracle_baseline_finite():
    loss = CRPSLoss(num_quantiles=9)
    oracle = OracleBaseline(scoring_rule=loss)
    result = oracle(_make_regression_batch())
    assert torch.isfinite(result).all()


# ---------------------------------------------------------------------------
# Oracle semantics
# ---------------------------------------------------------------------------

def test_oracle_baseline_near_zero_floor():
    """Oracle floor should be near zero: a perfect prediction (point mass at y_true)
    achieves zero CRPS. The oracle baseline approximates this lower bound."""
    loss = CRPSLoss(num_quantiles=9)
    oracle = OracleBaseline(scoring_rule=loss)
    batch = _make_regression_batch(B=4, train_n=10, test_n=5)
    result = oracle(batch)
    # Oracle floor should be non-negative and close to zero
    assert (result >= 0).all()
    assert result.max().item() < 1e-4, (
        f"Oracle floor should be ~0 for a perfect prediction, got {result}"
    )


def test_oracle_baseline_regret_positive_for_bad_model():
    """A model with high CRPS gives positive regret = model_loss - oracle_floor."""
    loss = CRPSLoss(num_quantiles=9)
    oracle = OracleBaseline(scoring_rule=loss)
    batch = _make_regression_batch(B=3, train_n=10, test_n=6)

    oracle_floor = oracle(batch)

    # Construct a deliberately bad prediction: all quantiles far from y_test.
    train_n = int(batch.train_sizes.min().item())
    test_n = batch.X.shape[1] - train_n
    num_q = 9
    # Bad predictions: quantiles at 100.0 while y ~ N(0,1)
    bad_prediction = torch.full((3, test_n, num_q), 100.0)
    tau = torch.linspace(0.0, 1.0, num_q + 2)[1:-1]
    y_test = batch.y[:, train_n : train_n + test_n]
    model_crps = crps_from_quantiles(bad_prediction, y_test, tau).mean(dim=1)

    regret = model_crps - oracle_floor
    assert (regret > 0).all(), f"Expected positive regret for bad model, got {regret}"


def test_oracle_baseline_regret_near_zero_for_good_model():
    """A model whose quantiles bracket the true y tightly gives near-zero regret."""
    loss = CRPSLoss(num_quantiles=9)
    oracle = OracleBaseline(scoring_rule=loss)
    batch = _make_regression_batch(B=2, train_n=10, test_n=5)

    oracle_floor = oracle(batch)

    # Construct near-perfect predictions: all quantiles ≈ y_test (point mass).
    train_n = int(batch.train_sizes.min().item())
    test_n = batch.X.shape[1] - train_n
    num_q = 9
    tau = torch.linspace(0.0, 1.0, num_q + 2)[1:-1]
    y_test = batch.y[:, train_n : train_n + test_n]
    # Perfect point-mass prediction: every quantile equals the true y
    good_prediction = y_test.unsqueeze(-1).expand(-1, -1, num_q)
    model_crps = crps_from_quantiles(good_prediction, y_test, tau).mean(dim=1)

    regret = model_crps - oracle_floor
    # Regret should be near zero (both model and oracle achieve ~0 CRPS)
    assert (regret.abs() < 1e-4).all(), (
        f"Expected near-zero regret for perfect model, got {regret}"
    )
