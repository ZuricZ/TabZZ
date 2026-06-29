import pytest
import torch

from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.interfaces.scoring import ScoringRule
from tabzz.losses.signal_crps import SignalCRPS


def _batch(B, T, train, y, f):
    return SyntheticBatch(
        X=torch.zeros(B, T, 3),
        y=y,
        d=torch.full((B,), 3, dtype=torch.long),
        seq_lens=torch.full((B,), T, dtype=torch.long),
        train_sizes=torch.full((B,), train, dtype=torch.long),
        task="regression",
        f_signal=f,
    )


def test_signal_crps_is_scoring_rule():
    loss = SignalCRPS(num_quantiles=99)
    assert isinstance(loss, ScoringRule)
    assert loss.is_strictly_proper is True


def test_signal_crps_returns_B_and_ignores_noise_half():
    B, T, train, m = 3, 12, 6, 99
    f = torch.randn(B, T)
    batch = _batch(B, T, train, y=torch.randn(B, T), f=f)
    signal_q = torch.randn(B, T - train, m)
    noise_a = torch.cat([signal_q, torch.randn(B, T - train, m)], dim=-1)
    noise_b = torch.cat([signal_q, torch.randn(B, T - train, m)], dim=-1)
    loss = SignalCRPS(num_quantiles=m)
    out_a = loss(noise_a, batch)
    out_b = loss(noise_b, batch)
    assert out_a.shape == (B,)
    # Score depends only on the signal half -> identical despite different noise halves.
    assert torch.allclose(out_a, out_b, atol=1e-6)


def test_signal_crps_zero_when_signal_is_point_mass_at_f():
    B, T, train, m = 2, 8, 4, 51
    f = torch.full((B, T), 2.0)
    batch = _batch(B, T, train, y=torch.randn(B, T), f=f)
    signal_q = torch.full((B, T - train, m), 2.0)
    pred = torch.cat([signal_q, torch.zeros(B, T - train, m)], dim=-1)
    out = SignalCRPS(num_quantiles=m)(pred, batch)
    assert torch.allclose(out, torch.zeros(B), atol=1e-6)


def test_signal_crps_requires_f_signal():
    B, T, train, m = 2, 8, 4, 51
    batch = SyntheticBatch(
        X=torch.zeros(B, T, 3),
        y=torch.randn(B, T),
        d=torch.full((B,), 3, dtype=torch.long),
        seq_lens=torch.full((B,), T, dtype=torch.long),
        train_sizes=torch.full((B,), train, dtype=torch.long),
        task="regression",
    )
    pred = torch.randn(B, T - train, 2 * m)
    with pytest.raises(ValueError, match="requires batch.f_signal"):
        SignalCRPS(num_quantiles=m)(pred, batch)
