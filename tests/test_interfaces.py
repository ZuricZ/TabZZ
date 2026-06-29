import pytest
import torch

from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.interfaces.loss import Loss
from tabzz.interfaces.model import Model
from tabzz.interfaces.prior import Prior


def test_synthetic_batch_split():
    B, T, H = 4, 16, 8
    batch = SyntheticBatch(
        X=torch.randn(B, T, H),
        y=torch.randint(0, 3, (B, T)),
        d=torch.full((B,), H, dtype=torch.long),
        seq_lens=torch.full((B,), T, dtype=torch.long),
        train_sizes=torch.full((B,), 12, dtype=torch.long),
    )
    X_tr, y_tr, X_te, y_te = batch.split(0)
    assert X_tr.shape == (12, H)
    assert y_tr.shape == (12,)
    assert X_te.shape == (T - 12, H)
    assert y_te.shape == (T - 12,)


def test_prior_is_abstract():
    with pytest.raises(TypeError):
        Prior()


def test_loss_is_abstract():
    with pytest.raises(TypeError):
        Loss()


def test_model_is_abstract():
    with pytest.raises(TypeError):
        Model()
