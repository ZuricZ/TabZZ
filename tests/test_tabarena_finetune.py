import numpy as np
import torch

from tabzz.config.base import ModelConfig
from tabzz.eval.tabarena import FinetuneConfig, batch_from_split, finetune_on_task

NUM_Q = 21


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


def test_finetune_runs_and_returns_model():
    X, y = _toy_regression()
    train_idx = np.arange(28)
    val_idx = np.arange(28, 34)
    model = finetune_on_task(
        _cfg(),
        X,
        y,
        train_idx,
        val_idx,
        device="cpu",
        cfg=FinetuneConfig(max_steps=6, eval_every=2, patience=2, min_train_rows=8),
    )
    # Predict on held rows: quantiles are finite and non-crossing.
    test_idx = np.arange(34, 40)
    batch = batch_from_split(X, y, train_idx, test_idx)
    with torch.no_grad():
        q = model.forward_train(batch)
    assert q.shape == (1, 6, NUM_Q)
    assert torch.isfinite(q).all()
    assert (q[..., 1:] >= q[..., :-1] - 1e-4).all()  # monotone head


def test_finetune_skips_when_too_few_train_rows():
    X, y = _toy_regression(n=20)
    # min_train_rows above the available train rows → returns un-finetuned model.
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
