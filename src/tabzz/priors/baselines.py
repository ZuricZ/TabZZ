from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import torch
from sklearn.neighbors import KNeighborsClassifier
from torch import Tensor

from tabzz.interfaces.dataset import SyntheticBatch


class Baseline(ABC):
    """Estimates the attainable loss floor ℓ★(D) per dataset.

    Returns shape (B,): one non-negative value per dataset in the batch.
    Used by TiltedPrior to compute excess loss g_θ(D) = ℓ_θ(D) - ℓ★(D).
    """

    @abstractmethod
    def __call__(self, batch: SyntheticBatch) -> Tensor:
        """Return (B,) floor estimates, no gradient."""


class SurrogateBaseline(Baseline):
    """Approximates ℓ^Bayes by fitting a fast kNN on each dataset's train split.

    For dataset i: fit kNN on (X_train_i, y_train_i), evaluate NLL on X_test_i.
    Approximates the best attainable predictor given D_train without knowing psi.
    No SCM internals required. Conditions on the same information as the PPD.
    """

    def __init__(self, n_neighbors: int = 5) -> None:
        self.n_neighbors = n_neighbors

    def __call__(self, batch: SyntheticBatch) -> Tensor:
        """Return (B,) kNN NLL estimates for each dataset in the batch.

        Args:
            batch: A SyntheticBatch with X, y, and train_sizes.

        Returns:
            Tensor of shape (B,) with non-negative NLL estimates. No gradient.
        """
        B = batch.X.shape[0]
        baselines = torch.zeros(B, dtype=torch.float32)

        for i in range(B):
            X_tr, y_tr, X_te, y_te = batch.split(i)
            X_tr_np = X_tr.detach().cpu().numpy()
            y_tr_np = y_tr.detach().cpu().numpy()
            X_te_np = X_te.detach().cpu().numpy()
            y_te_np = y_te.detach().cpu().numpy()

            n_neighbors = min(self.n_neighbors, len(y_tr_np))
            knn = KNeighborsClassifier(n_neighbors=n_neighbors)
            knn.fit(X_tr_np, y_tr_np)
            probs = knn.predict_proba(X_te_np)  # (test_size, n_classes)
            log_probs = np.log(np.clip(probs, 1e-10, 1.0))

            classes = knn.classes_
            class_to_idx = {int(c): j for j, c in enumerate(classes)}
            n_test = len(y_te_np)
            nll_per_row = np.zeros(n_test)
            for r, label in enumerate(y_te_np):
                idx = class_to_idx.get(int(label), 0)
                nll_per_row[r] = -log_probs[r, idx]
            baselines[i] = float(np.mean(nll_per_row))

        return baselines


class ProgressBaseline(Baseline):
    """Reward-free baseline: R = -Delta_t ℓ_θ(D) (negative loss drop, EMA-smoothed).

    Uses a batch-level EMA — no per-dataset tracking needed.
    Collapse-proof: pure-noise datasets sit flat at their noise floor (Delta_t ≈ 0);
    under-identified datasets are likewise flat. Both get near-zero reward.
    Requires no SCM internals and no surrogate model.
    """

    def __init__(self, ema_alpha: float = 0.05) -> None:
        self.ema_alpha = ema_alpha
        self._ema: float | None = None

    def update(self, current_mean_loss: float) -> None:
        """Call once per training step with the current batch mean loss.

        Args:
            current_mean_loss: Mean loss value for the current training step.
        """
        if self._ema is None:
            self._ema = current_mean_loss
        else:
            self._ema = (1 - self.ema_alpha) * self._ema + self.ema_alpha * current_mean_loss

    def __call__(self, batch: SyntheticBatch) -> Tensor:
        """Return constant baseline equal to the EMA (same value for all datasets).

        Args:
            batch: A SyntheticBatch used only to determine batch size B.

        Returns:
            Tensor of shape (B,) with the EMA value broadcast across all datasets,
            or zeros if update() has not been called yet.
        """
        if self._ema is None:
            return torch.zeros(batch.X.shape[0])
        B = batch.X.shape[0]
        return torch.full((B,), self._ema, dtype=torch.float32)
