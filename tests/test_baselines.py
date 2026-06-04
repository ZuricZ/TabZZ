import torch
import pytest
from tabzz.priors.baselines import SurrogateBaseline, ProgressBaseline
from tabzz.interfaces.dataset import SyntheticBatch


def _make_batch(B=4, T=20, H=6, C=3, train_n=15):
    return SyntheticBatch(
        X=torch.randn(B, T, H),
        y=torch.randint(0, C, (B, T)),
        d=torch.full((B,), H, dtype=torch.long),
        seq_lens=torch.full((B,), T, dtype=torch.long),
        train_sizes=torch.full((B,), train_n, dtype=torch.long),
    )


def test_surrogate_baseline_shape():
    baseline = SurrogateBaseline(n_neighbors=3)
    batch = _make_batch()
    values = baseline(batch)
    assert values.shape == (4,)


def test_surrogate_baseline_nonnegative():
    baseline = SurrogateBaseline(n_neighbors=3)
    batch = _make_batch()
    values = baseline(batch)
    assert (values >= 0).all()


def test_surrogate_baseline_finite():
    baseline = SurrogateBaseline(n_neighbors=3)
    batch = _make_batch()
    values = baseline(batch)
    assert torch.isfinite(values).all()


def test_surrogate_baseline_no_grad():
    baseline = SurrogateBaseline(n_neighbors=3)
    batch = _make_batch()
    values = baseline(batch)
    assert not values.requires_grad


def test_progress_baseline_before_update():
    baseline = ProgressBaseline()
    batch = _make_batch()
    values = baseline(batch)
    assert (values == 0).all()


def test_progress_baseline_after_update():
    baseline = ProgressBaseline()
    baseline.update(2.0)
    baseline.update(1.5)
    batch = _make_batch()
    values = baseline(batch)
    assert values.shape == (4,)
    assert (values > 0).all()
    assert torch.allclose(values, values[0].expand(4))  # constant across batch
