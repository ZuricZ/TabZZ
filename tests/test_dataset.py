import torch

from tabzz.interfaces.dataset import SyntheticBatch


def test_synthetic_batch_f_signal_defaults_none():
    b = SyntheticBatch(
        X=torch.zeros(2, 5, 3),
        y=torch.zeros(2, 5),
        d=torch.tensor([3, 3]),
        seq_lens=torch.tensor([5, 5]),
        train_sizes=torch.tensor([3, 3]),
    )
    assert b.f_signal is None


def test_synthetic_batch_f_signal_set():
    f = torch.randn(2, 5)
    b = SyntheticBatch(
        X=torch.zeros(2, 5, 3),
        y=torch.zeros(2, 5),
        d=torch.tensor([3, 3]),
        seq_lens=torch.tensor([5, 5]),
        train_sizes=torch.tensor([3, 3]),
        f_signal=f,
    )
    assert torch.equal(b.f_signal, f)
    assert b.f_signal.shape == (2, 5)
