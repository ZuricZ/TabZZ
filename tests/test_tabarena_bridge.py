import numpy as np
import torch

from tabzz.eval.tabarena import batch_from_split


def test_batch_shapes_and_train_boundary():
    X = np.arange(40, dtype=np.float32).reshape(10, 4)
    y = np.arange(10, dtype=np.float32)
    train_idx = np.array([0, 1, 2, 3, 4, 5])
    test_idx = np.array([6, 7, 8, 9])
    batch = batch_from_split(X, y, train_idx, test_idx)
    assert batch.X.shape == (1, 10, 4)
    assert batch.y.shape == (1, 10)
    assert int(batch.train_sizes[0]) == 6
    assert int(batch.seq_lens[0]) == 10
    assert int(batch.d[0]) == 4
    assert batch.task == "regression"


def test_train_rows_precede_test_rows():
    X = np.arange(40, dtype=np.float32).reshape(10, 4)
    y = np.arange(10, dtype=np.float32)
    train_idx = np.array([2, 5, 7])
    test_idx = np.array([0, 9])
    batch = batch_from_split(X, y, train_idx, test_idx)
    order = np.concatenate([train_idx, test_idx])
    assert torch.allclose(batch.X[0], torch.as_tensor(X[order]))
    assert torch.allclose(batch.y[0], torch.as_tensor(y[order]))


def test_split_helper_recovers_partition():
    X = np.random.default_rng(0).normal(size=(12, 3)).astype(np.float32)
    y = np.random.default_rng(1).normal(size=12).astype(np.float32)
    train_idx = np.array([0, 1, 2, 3, 4, 5, 6, 7])
    test_idx = np.array([8, 9, 10, 11])
    batch = batch_from_split(X, y, train_idx, test_idx)
    X_tr, y_tr, X_te, y_te = batch.split(0)
    assert X_tr.shape == (8, 3) and X_te.shape == (4, 3)
    assert torch.allclose(X_te, torch.as_tensor(X[test_idx]))
