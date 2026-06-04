import numpy as np
import torch
import pytest
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier

from tabzz.priors.baselines import (
    SklearnBaseline, SurrogateBaseline, ProgressBaseline, nll_scorer,
)
from tabzz.interfaces.dataset import SyntheticBatch


def _make_batch(B=4, T=20, H=6, C=3, train_n=15):
    return SyntheticBatch(
        X=torch.randn(B, T, H),
        y=torch.randint(0, C, (B, T)),
        d=torch.full((B,), H, dtype=torch.long),
        seq_lens=torch.full((B,), T, dtype=torch.long),
        train_sizes=torch.full((B,), train_n, dtype=torch.long),
    )


# --- SklearnBaseline ---

def test_sklearn_baseline_shape():
    baseline = SklearnBaseline(KNeighborsClassifier(n_neighbors=3))
    assert baseline(_make_batch()).shape == (4,)


def test_sklearn_baseline_nonnegative():
    baseline = SklearnBaseline(KNeighborsClassifier(n_neighbors=3))
    assert (baseline(_make_batch()) >= 0).all()


def test_sklearn_baseline_finite():
    baseline = SklearnBaseline(KNeighborsClassifier(n_neighbors=3))
    assert torch.isfinite(baseline(_make_batch())).all()


def test_sklearn_baseline_no_grad():
    baseline = SklearnBaseline(KNeighborsClassifier(n_neighbors=3))
    assert not baseline(_make_batch()).requires_grad


def test_sklearn_baseline_does_not_mutate_estimator():
    est = KNeighborsClassifier(n_neighbors=3)
    baseline = SklearnBaseline(est)
    baseline(_make_batch())
    assert not hasattr(est, "classes_"), "estimator should not be fitted in-place"


def test_sklearn_baseline_custom_estimator():
    baseline = SklearnBaseline(RandomForestClassifier(n_estimators=5, random_state=0))
    values = baseline(_make_batch())
    assert values.shape == (4,)
    assert (values >= 0).all()


def test_sklearn_baseline_custom_scoring_fn():
    def zero_scorer(estimator, X_te, y_te):
        return 0.0

    baseline = SklearnBaseline(KNeighborsClassifier(n_neighbors=3), scoring_fn=zero_scorer)
    values = baseline(_make_batch())
    assert torch.all(values == 0.0)


# --- SurrogateBaseline alias ---

def test_surrogate_baseline_is_sklearn_baseline():
    assert isinstance(SurrogateBaseline(), SklearnBaseline)


def test_surrogate_baseline_shape():
    assert SurrogateBaseline(n_neighbors=3)(_make_batch()).shape == (4,)


def test_surrogate_baseline_nonnegative():
    assert (SurrogateBaseline(n_neighbors=3)(_make_batch()) >= 0).all()


def test_surrogate_baseline_finite():
    assert torch.isfinite(SurrogateBaseline(n_neighbors=3)(_make_batch())).all()


def test_surrogate_baseline_no_grad():
    assert not SurrogateBaseline(n_neighbors=3)(_make_batch()).requires_grad


# --- nll_scorer ---

def test_nll_scorer_returns_positive_float():
    from sklearn.neighbors import KNeighborsClassifier
    X = np.random.randn(20, 4)
    y = np.random.randint(0, 3, 20)
    est = KNeighborsClassifier(n_neighbors=3).fit(X, y)
    score = nll_scorer(est, X, y)
    assert isinstance(score, float)
    assert score >= 0.0


# --- ProgressBaseline ---

def test_progress_baseline_before_update():
    baseline = ProgressBaseline()
    assert (ProgressBaseline()(_make_batch()) == 0).all()


def test_progress_baseline_after_update():
    baseline = ProgressBaseline()
    baseline.update(2.0)
    baseline.update(1.5)
    values = baseline(_make_batch())
    assert values.shape == (4,)
    assert (values > 0).all()
    assert torch.allclose(values, values[0].expand(4))
