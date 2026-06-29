import pytest
import torch

from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.losses.signal_crps import SignalCRPS
from tabzz.priors.baselines import SignalRegretBaseline, make_baseline


def _batch(B=3, T=8):
    return SyntheticBatch(
        X=torch.zeros(B, T, 3),
        y=torch.randn(B, T),
        d=torch.full((B,), 3, dtype=torch.long),
        seq_lens=torch.full((B,), T, dtype=torch.long),
        train_sizes=torch.full((B,), 4, dtype=torch.long),
        task="regression",
    )


class _ImproperLoss:
    """A ScoringRule-shaped loss that is NOT strictly proper (for the guard test)."""

    is_strictly_proper = False

    def __call__(self, prediction, batch):
        return prediction.new_zeros(prediction.shape[0])


def test_signal_regret_baseline_returns_zeros():
    base = SignalRegretBaseline(SignalCRPS(num_quantiles=9))
    out = base(_batch(B=3))
    assert out.shape == (3,)
    assert torch.allclose(out, torch.zeros(3))
    assert base.requires_proper_loss is True


def test_make_baseline_signal_regret():
    base = make_baseline("signal_regret", SignalCRPS(num_quantiles=9))
    assert isinstance(base, SignalRegretBaseline)


def test_make_baseline_signal_regret_rejects_improper_loss():
    with pytest.raises(ValueError, match="strictly proper"):
        make_baseline("signal_regret", _ImproperLoss())
