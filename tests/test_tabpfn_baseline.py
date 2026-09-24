import numpy as np
import torch
from scipy.stats import norm

from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.losses.crps import CRPSLoss
from tabzz.priors.baselines import Baseline, TabPFNRegretBaseline, make_baseline


def _reg_batch(B=3, T=32, H=5, train_n=24):
    return SyntheticBatch(
        X=torch.randn(B, T, H),
        y=torch.randn(B, T),
        d=torch.full((B,), H, dtype=torch.long),
        seq_lens=torch.full((B,), T, dtype=torch.long),
        train_sizes=torch.full((B,), train_n, dtype=torch.long),
        task="regression",
    )


def _fake_predict(self, X_tr, y_tr, X_te):
    """Stand in for the TabPFN GPU forward — Gaussian quantiles from train stats."""
    mu = float(np.mean(y_tr))
    sd = max(float(np.std(y_tr)), 1e-6)
    return np.tile(mu + sd * norm.ppf(self._tau), (len(X_te), 1))


def test_tabpfn_baseline_is_baseline():
    assert isinstance(TabPFNRegretBaseline(CRPSLoss(99), num_quantiles=99), Baseline)


def test_tabpfn_requires_proper_loss():
    assert TabPFNRegretBaseline(CRPSLoss(99)).requires_proper_loss is True


def test_tabpfn_baseline_valid_scores(monkeypatch):
    monkeypatch.setattr(TabPFNRegretBaseline, "_predict_quantiles", _fake_predict)
    rb = TabPFNRegretBaseline(CRPSLoss(99), num_quantiles=99)
    out = rb(_reg_batch())
    assert out.shape == (3,)
    assert torch.isfinite(out).all() and (out >= 0).all()


def test_tabpfn_trivial_floor_on_small_train(monkeypatch):
    monkeypatch.setattr(TabPFNRegretBaseline, "_predict_quantiles", _fake_predict)
    rb = TabPFNRegretBaseline(CRPSLoss(99), num_quantiles=99, min_train_rows=100)
    out = rb(_reg_batch(train_n=10))  # 10 < 100 -> Gaussian floor, never TabPFN
    assert out.shape == (3,) and torch.isfinite(out).all() and (out > 0).all()


def test_tabpfn_baseline_last_valid(monkeypatch):
    """F7: a constant-train-target dataset is marked invalid, not scored as a
    (near-)perfect TabPFN reference."""
    monkeypatch.setattr(TabPFNRegretBaseline, "_predict_quantiles", _fake_predict)
    B, T, H, train_n = 2, 32, 5, 24
    y = torch.randn(B, T)
    y[0, :train_n] = 3.0  # constant train target -> floor dataset
    batch = SyntheticBatch(
        X=torch.randn(B, T, H),
        y=y,
        d=torch.full((B,), H, dtype=torch.long),
        seq_lens=torch.full((B,), T, dtype=torch.long),
        train_sizes=torch.full((B,), train_n, dtype=torch.long),
        task="regression",
    )
    rb = TabPFNRegretBaseline(CRPSLoss(99), num_quantiles=99)
    rb(batch)
    assert rb.last_valid.tolist() == [False, True]


def test_factory_regret_tabpfn():
    rb = make_baseline("regret_tabpfn", CRPSLoss(99))
    assert isinstance(rb, TabPFNRegretBaseline) and rb.requires_proper_loss is True
