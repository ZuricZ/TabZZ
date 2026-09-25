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


def test_factory_regret_tabpfn_uses_single_estimator():
    """I5/F18: training-time TabPFN reference must match TabICL's non-ensembled
    forward_train — n_estimators=1, not the multi-estimator default."""
    rb = make_baseline("regret_tabpfn", CRPSLoss(99))
    assert rb.n_estimators == 1


def test_tabpfn_baseline_matches_loss_fn_on_matched_quantiles(monkeypatch):
    """F18: when the reference's _predict_quantiles returns exactly the
    quantiles the model side would produce, the baseline CRPS equals
    loss_fn(model_quantiles) per dataset within 1e-4. num_ref_quantiles is
    set equal to num_quantiles so the anchor->grid interpolation is an
    identity (np.interp at matching breakpoints returns the anchors exactly),
    ruling out interpolation as a source of mismatch."""
    B, T, H, train_n = 3, 32, 5, 24
    num_q = 99
    test_size = T - train_n
    batch = _reg_batch(B=B, T=T, H=H, train_n=train_n)
    loss_fn = CRPSLoss(num_q)

    torch.manual_seed(0)
    base = torch.randn(B, test_size, 1)
    model_quantiles = base + torch.linspace(-1.0, 1.0, num_q).view(1, 1, num_q)
    model_quantiles, _ = torch.sort(model_quantiles, dim=-1)

    calls = {"i": 0}

    def _fake(self, X_tr, y_tr, X_te):
        q = model_quantiles[calls["i"]].numpy()
        calls["i"] += 1
        return q

    monkeypatch.setattr(TabPFNRegretBaseline, "_predict_quantiles", _fake)
    rb = TabPFNRegretBaseline(loss_fn, num_quantiles=num_q, num_ref_quantiles=num_q)

    expected = loss_fn(model_quantiles, batch)
    out = rb(batch)
    assert torch.allclose(out, expected, atol=1e-4)
