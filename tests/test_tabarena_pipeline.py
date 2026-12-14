import numpy as np
import torch

from tabzz.config.base import ModelConfig
from tabzz.eval.tabarena import (
    FinetuneConfig,
    batch_from_split,
    finetune_on_task,
    preprocess_split,
)

NUM_Q = 21


# --- preprocessing -----------------------------------------------------------


def _toy():
    # 3 numeric cols + 1 categorical col, with a missing numeric entry.
    X = np.array(
        [
            [1.0, 10.0, 100.0, "a"],
            [2.0, 20.0, 200.0, "b"],
            [3.0, np.nan, 300.0, "a"],
            [4.0, 40.0, 400.0, "c"],
            [5.0, 50.0, 500.0, "b"],
            [6.0, 60.0, 600.0, "a"],
        ],
        dtype=object,
    )
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    cat_mask = np.array([False, False, False, True])
    return X, y, cat_mask


def test_preprocess_shapes_and_target_standardized():
    X, y, cat_mask = _toy()
    train_idx = np.array([0, 1, 2, 3])
    X_num, y_std, stats = preprocess_split(X, y, cat_mask, train_idx)
    assert X_num.shape == X.shape and X_num.dtype == np.float32
    assert np.isfinite(X_num).all()
    assert abs(y_std[train_idx].mean()) < 1e-5
    assert abs(y_std[train_idx].std() - 1.0) < 1e-5
    assert np.allclose(stats.invert(y_std), y, atol=1e-4)


def test_preprocess_no_leakage_uses_train_stats():
    X, y, cat_mask = _toy()
    train_idx = np.array([0, 1, 2])
    X_num, _, _ = preprocess_split(X, y, cat_mask, train_idx)
    col0 = X[:, 0].astype(float)
    expected = (col0 - col0[train_idx].mean()) / col0[train_idx].std()
    assert np.allclose(X_num[:, 0], expected, atol=1e-4)


def test_preprocess_categorical_and_missing():
    X, y, cat_mask = _toy()
    X_num, _, _ = preprocess_split(X, y, cat_mask, np.arange(6))
    assert set(np.unique(X_num[:, 3])).issubset({0.0, 1.0, 2.0})
    assert np.isfinite(X_num[2, 1])  # imputed nan


# --- bridge ------------------------------------------------------------------


def test_batch_shapes_and_train_boundary():
    X = np.arange(40, dtype=np.float32).reshape(10, 4)
    y = np.arange(10, dtype=np.float32)
    batch = batch_from_split(X, y, np.arange(6), np.arange(6, 10))
    assert batch.X.shape == (1, 10, 4) and batch.y.shape == (1, 10)
    assert int(batch.train_sizes[0]) == 6
    assert int(batch.seq_lens[0]) == 10 and int(batch.d[0]) == 4
    assert batch.task == "regression"


def test_batch_train_rows_precede_test_rows():
    X = np.arange(40, dtype=np.float32).reshape(10, 4)
    y = np.arange(10, dtype=np.float32)
    train_idx, test_idx = np.array([2, 5, 7]), np.array([0, 9])
    batch = batch_from_split(X, y, train_idx, test_idx)
    order = np.concatenate([train_idx, test_idx])
    assert torch.allclose(batch.X[0], torch.as_tensor(X[order]))
    assert torch.allclose(batch.y[0], torch.as_tensor(y[order]))


# --- finetune ----------------------------------------------------------------


def _toy_regression(n=40, p=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    w = rng.normal(size=p)
    y = (X @ w).astype(np.float32)
    y = (y - y.mean()) / (y.std() + 1e-6)
    return X, y


def _cfg():
    base = ModelConfig.tiny()
    base.task = "regression"
    base.num_quantiles = NUM_Q
    return base


def test_finetune_runs_and_predicts_monotone():
    X, y = _toy_regression()
    model = finetune_on_task(
        _cfg(),
        X,
        y,
        np.arange(28),
        np.arange(28, 34),
        device="cpu",
        cfg=FinetuneConfig(max_steps=6, eval_every=2, patience=2, min_train_rows=8),
    )
    batch = batch_from_split(X, y, np.arange(28), np.arange(34, 40))
    with torch.no_grad():
        q = model.forward_train(batch)
    assert q.shape == (1, 6, NUM_Q)
    assert torch.isfinite(q).all()
    assert (q[..., 1:] >= q[..., :-1] - 1e-4).all()  # monotone head


class _FakeReg:
    def __init__(self):
        self.seen_train = None

    def predict_quantiles(self, batch):
        self.seen_train = int(batch.train_sizes[0])
        n_test = batch.X.shape[1] - self.seen_train
        return [np.zeros((n_test, NUM_Q), dtype=np.float32)]


def test_in_context_predictor_caps_context():
    from tabzz.eval.tabarena import InContextPredictor
    from tabzz.eval.tabarena.loader import Split

    X = np.random.default_rng(0).normal(size=(200, 4)).astype(np.float32)
    y = np.random.default_rng(1).normal(size=200).astype(np.float32)
    split = Split(0, 0, np.arange(150), np.array([], dtype=int), np.arange(150, 200))
    batch = batch_from_split(X, y, split.train_idx, split.test_idx)

    reg = _FakeReg()
    InContextPredictor(reg, max_context=32).predict(X, y, split, batch)
    assert reg.seen_train == 32  # capped from 150

    reg2 = _FakeReg()
    InContextPredictor(reg2, max_context=500).predict(X, y, split, batch)
    assert reg2.seen_train == 150  # under the cap → unchanged


def test_finetune_skips_when_too_few_train_rows():
    X, y = _toy_regression(n=20)
    model = finetune_on_task(
        _cfg(),
        X,
        y,
        np.arange(10),
        np.arange(10, 14),
        device="cpu",
        cfg=FinetuneConfig(max_steps=50, min_train_rows=16),
    )
    assert model is not None


def test_chunked_test_prediction_equals_single_pass():
    """Test rows attend only to context rows, so predicting them in chunks is exact
    (needed for wide eval sets like qsar_tid_11, which OOMs in one pass)."""
    import torch

    from tabzz.eval.tabarena.pipeline import predict_in_chunks
    from tabzz.interfaces.dataset import SyntheticBatch
    from tests.helpers import tiny_regression_model

    torch.manual_seed(0)
    model = tiny_regression_model()
    model.eval()
    n_tr, n_te, H = 40, 25, 5
    X = torch.randn(1, n_tr + n_te, H)
    y = torch.randn(1, n_tr + n_te)
    b = SyntheticBatch(
        X=X,
        y=y,
        d=torch.tensor([H]),
        seq_lens=torch.tensor([n_tr + n_te]),
        train_sizes=torch.tensor([n_tr]),
        task="regression",
    )
    with torch.no_grad():
        full = model.forward_train(b)
        chunked = predict_in_chunks(model, b, max_test=7)
    assert chunked.shape == full.shape
    torch.testing.assert_close(chunked, full, rtol=1e-4, atol=1e-5)
