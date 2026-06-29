# tests/test_regression_data.py
import torch

from tabzz.adapters.scm_factory import generate_scm_dataset
from tabzz.interfaces.dataset import SyntheticBatch


def test_regression_yields_continuous_y():
    X, y, d = generate_scm_dataset(
        hp_dict={},
        seq_len=64,
        num_features=5,
        train_size=48,
        max_features=20,
        max_classes=10,
        device="cpu",
        task="regression",
    )
    assert X.shape == (64, 20)
    assert y.shape == (64,)
    assert y.dtype == torch.float32
    assert torch.isfinite(y).all()
    # continuous target: more distinct values than any class count
    assert torch.unique(y).numel() > 10


def test_batch_task_field_roundtrips():
    b = SyntheticBatch(
        X=torch.randn(2, 8, 4),
        y=torch.randn(2, 8),
        d=torch.full((2,), 4, dtype=torch.long),
        seq_lens=torch.full((2,), 8, dtype=torch.long),
        train_sizes=torch.full((2,), 6, dtype=torch.long),
        task="regression",
    )
    assert b.task == "regression"
    # split still works on float y
    _, y_tr, _, y_te = b.split(0)
    assert y_tr.dtype == torch.float32 and y_te.shape == (2,)


def test_classification_path_default_unchanged():
    X, y, d = generate_scm_dataset(
        hp_dict={},
        seq_len=64,
        num_features=5,
        train_size=48,
        max_features=20,
        max_classes=10,
        device="cpu",
    )
    assert y.dtype == torch.int64  # default task still discretizes
