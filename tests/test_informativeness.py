import torch

from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.eval.informativeness import signal_informativeness


def _batch(X, f, train):
    B, T, _ = X.shape
    return SyntheticBatch(
        X=X, y=torch.zeros(B, T),
        d=torch.full((B,), X.shape[-1], dtype=torch.long),
        seq_lens=torch.full((B,), T, dtype=torch.long),
        train_sizes=torch.full((B,), train, dtype=torch.long),
        task="regression", f_signal=f,
    )


def test_learnable_signal_has_high_R2():
    torch.manual_seed(0)
    B, T = 2, 120
    X = torch.randn(B, T, 4)
    f = X[:, :, 0] + 0.5 * X[:, :, 1]          # signal is a function of X
    out = signal_informativeness(_batch(X, f, train=80))
    assert out.shape == (B,)
    assert (out > 0.5).all()


def test_pure_noise_signal_has_low_R2():
    torch.manual_seed(0)
    B, T = 2, 120
    X = torch.randn(B, T, 4)
    f = torch.randn(B, T)                       # signal independent of X
    out = signal_informativeness(_batch(X, f, train=80))
    # R² of an unlearnable target is near 0 or negative.
    assert (out < 0.3).all()
