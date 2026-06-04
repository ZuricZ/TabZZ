import torch
from tabzz.losses.nll import NLLLoss
from tabzz.interfaces.dataset import SyntheticBatch


def _make_batch(B=4, T=16, H=8, C=3, train_n=12):
    return SyntheticBatch(
        X=torch.randn(B, T, H),
        y=torch.randint(0, C, (B, T)),
        d=torch.full((B,), H, dtype=torch.long),
        seq_lens=torch.full((B,), T, dtype=torch.long),
        train_sizes=torch.full((B,), train_n, dtype=torch.long),
    )


def test_nll_loss_shape():
    loss_fn = NLLLoss()
    batch = _make_batch(B=4, T=16, C=3, train_n=12)
    logits = torch.randn(4, 4, 3)   # (B=4, test_size=4, C=3)
    losses = loss_fn(logits, batch)
    assert losses.shape == (4,)
    assert (losses >= 0).all()


def test_nll_loss_perfect_predictions_near_zero():
    loss_fn = NLLLoss()
    B, test_size, C = 2, 4, 3
    batch = _make_batch(B=B, T=16, C=C, train_n=12)
    batch.y[:, 12:] = 0   # all test labels = class 0
    logits = torch.full((B, test_size, C), -1e6)
    logits[:, :, 0] = 10.0  # all mass on class 0
    losses = loss_fn(logits, batch)
    assert (losses < 0.01).all()


def test_nll_loss_requires_grad():
    loss_fn = NLLLoss()
    batch = _make_batch()
    logits = torch.randn(4, 4, 3, requires_grad=True)
    losses = loss_fn(logits, batch)
    losses.sum().backward()
    assert logits.grad is not None
