"""Surrogate floor backed by any sklearn-compatible estimator.

`SklearnBaseline` fits a fresh clone of an estimator per dataset and scores it
on the test split via a pluggable `scoring_fn`, decoupling the estimator from
the loss metric. `SurrogateBaseline` is the backward-compatible kNN preset.
"""

from typing import Protocol

import numpy as np
import torch
from sklearn.base import clone
from sklearn.neighbors import KNeighborsClassifier
from torch import Tensor

from tabzz.interfaces.dataset import SyntheticBatch

from .base import Baseline


class ScoringFn(Protocol):
    """Callable that scores a fitted sklearn estimator on a test split.

    Args:
        estimator: A fitted sklearn-compatible estimator.
        X_te: Test features as a numpy array of shape (test_size, n_features).
        y_te: Test labels as a numpy array of shape (test_size,).

    Returns:
        A non-negative scalar loss estimate (float).
    """

    def __call__(self, estimator, X_te: np.ndarray, y_te: np.ndarray) -> float: ...


def nll_scorer(estimator, X_te: np.ndarray, y_te: np.ndarray) -> float:
    """NLL scoring function for sklearn classifiers.

    Uses predict_proba and computes mean cross-entropy on the test split.
    Default scoring function for SklearnBaseline when loss_fn is None.

    Args:
        estimator: Fitted sklearn classifier with predict_proba.
        X_te: Test features, shape (test_size, n_features).
        y_te: Test labels, shape (test_size,).

    Returns:
        Mean NLL (nats) over the test rows.
    """
    probs = estimator.predict_proba(X_te)           # (test_size, n_classes)
    log_probs = np.log(np.clip(probs, 1e-10, 1.0))
    classes = list(estimator.classes_)
    class_to_idx = {int(c): j for j, c in enumerate(classes)}
    nll = np.mean([
        -log_probs[r, class_to_idx.get(int(y_te[r]), 0)]
        for r in range(len(y_te))
    ])
    return float(nll)


class SklearnBaseline(Baseline):
    """Attainable-loss baseline backed by any sklearn-compatible estimator.

    For each dataset in the batch: clones the estimator, fits it on the train
    split, evaluates it on the test split via scoring_fn, and returns that
    score as ℓ★(D_i). The estimator is never mutated — a fresh clone is used
    per dataset per call.

    The scoring_fn decouples the estimator from the loss metric, so the same
    baseline works with NLL today and CRPS when Direction 2 lands:

        SklearnBaseline(XGBClassifier(), nll_scorer)        # D1
        SklearnBaseline(QuantileRegressor(), crps_scorer)   # D2

    Args:
        estimator: Any sklearn-compatible estimator. Cloned per dataset.
        scoring_fn: Callable (estimator, X_te, y_te) -> float. Defaults to
            nll_scorer (predict_proba + cross-entropy).
    """

    def __init__(
        self,
        estimator,
        scoring_fn: ScoringFn | None = None,
    ) -> None:
        self.estimator = estimator
        self.scoring_fn: ScoringFn = scoring_fn if scoring_fn is not None else nll_scorer

    def __call__(self, batch: SyntheticBatch) -> Tensor:
        """Fit estimator on each dataset's train split; score on test split.

        Args:
            batch: SyntheticBatch with X, y, train_sizes.

        Returns:
            (B,) tensor of per-dataset ℓ★ estimates. No gradient.
        """
        B = batch.X.shape[0]
        baselines = torch.zeros(B, dtype=torch.float32)

        for i in range(B):
            X_tr, y_tr, X_te, y_te = batch.split(i)
            X_tr_np = X_tr.detach().cpu().numpy()
            y_tr_np = y_tr.detach().cpu().numpy()
            X_te_np = X_te.detach().cpu().numpy()
            y_te_np = y_te.detach().cpu().numpy()

            est = clone(self.estimator)
            est.fit(X_tr_np, y_tr_np)
            baselines[i] = self.scoring_fn(est, X_te_np, y_te_np)

        return baselines


def SurrogateBaseline(n_neighbors: int = 5) -> SklearnBaseline:
    """kNN surrogate baseline (backward-compatible alias for SklearnBaseline).

    Args:
        n_neighbors: Number of neighbours for KNeighborsClassifier.

    Returns:
        SklearnBaseline wrapping KNeighborsClassifier with nll_scorer.
    """
    return SklearnBaseline(KNeighborsClassifier(n_neighbors=n_neighbors))
