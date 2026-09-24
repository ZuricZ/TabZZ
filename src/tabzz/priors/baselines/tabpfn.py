"""TabPFN reference floor for regression regret (proper CRPS, GPU forward pass).

A foundation-model competitor for the regret reward, in place of the GBDT: fit
TabPFN in-context on each dataset's train split and score its predictive
distribution with CRPS. Unlike the CatBoost MultiQuantile reference (per-dataset
CPU training — the wall-time bottleneck), TabPFN is a single GPU forward pass
that only stores the context, so the reference is fast and on-device. CRPS keeps
the reward strictly proper (unlike the RMSE variant).

Reward reading: the regret ``ℓ_θ − ℓ_TabPFN`` is positive where TabICL loses to
the other foundation model — the small/medium IID regime where FMs beat trees —
complementary to the GBDT reference (which exposes the tree-dominated off-IID and
large-data regimes).
"""

import numpy as np
import torch
from scipy.stats import norm as scipy_norm
from torch import Tensor

from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.interfaces.scoring import ScoringRule
from tabzz.losses.crps import crps_scorer

from .base import Baseline
from .regret import _MIN_TARGET_STD, interp_extrap


class TabPFNRegretBaseline(Baseline):
    """TabPFN reference baseline for regression regret (proper CRPS).

    requires_proper_loss = True: ``ℓ_θ − ℓ★`` is a valid regret only when ℓ is
    the same proper scoring rule (CRPS) used to score the reference.

    Fits TabPFN per dataset (GPU forward pass; ``fit`` only stores context),
    predicts quantiles, interpolates onto the CRPS grid, and scores CRPS.

    Args:
        scoring_rule: A ScoringRule instance (kept for interface parity; scoring
            uses crps_scorer for CPU-side evaluation).
        num_quantiles: CRPS grid size (matches the head's num_quantiles).
        min_train_rows: Below this, use the feature-agnostic Gaussian floor.
        num_ref_quantiles: Number of quantile levels requested from TabPFN, then
            interpolated up to num_quantiles for scoring (coarse is fine — CRPS is
            smooth in τ — and cheaper than 999 quantiles).
        device: TabPFN device ("auto" picks CUDA when available).
        n_estimators: TabPFN ensemble size (lower = faster).
        ignore_pretraining_limits: Allow datasets beyond TabPFN's nominal
            size/feature limits (warns instead of erroring).

    Raises:
        ImportError: If the ``tabpfn`` package is not installed.
    """

    requires_proper_loss: bool = True

    def __init__(
        self,
        scoring_rule: ScoringRule,
        num_quantiles: int = 999,
        min_train_rows: int = 8,
        num_ref_quantiles: int = 49,
        device: str = "auto",
        n_estimators: int = 8,
        ignore_pretraining_limits: bool = True,
    ) -> None:
        self.scoring_rule = scoring_rule
        self.num_quantiles = num_quantiles
        self.min_train_rows = min_train_rows
        self.num_ref_quantiles = num_ref_quantiles
        self.device = device
        self.n_estimators = n_estimators
        self.ignore_pretraining_limits = ignore_pretraining_limits
        self._tau = np.linspace(0.0, 1.0, num_quantiles + 2)[1:-1]  # (m,)
        self._ref_alphas = np.linspace(0.0, 1.0, num_ref_quantiles + 2)[1:-1]
        self._reg = None  # lazily constructed (loads weights on first fit)

    def _regressor(self):
        if self._reg is None:
            from tabpfn import TabPFNRegressor

            self._reg = TabPFNRegressor(
                device=self.device,
                n_estimators=self.n_estimators,
                ignore_pretraining_limits=self.ignore_pretraining_limits,
                random_state=0,
            )
        return self._reg

    def _predict_quantiles(self, X_tr, y_tr, X_te):
        """Fit TabPFN and return test quantiles at self._tau.

        Returns:
            q: (test_size, num_quantiles), non-decreasing per row.
        """
        reg = self._regressor()
        reg.fit(X_tr, y_tr)
        qa = np.atleast_2d(
            np.asarray(reg.predict(X_te, output_type="quantiles", quantiles=list(self._ref_alphas)))
        )
        # predict("quantiles") returns one array per requested level → (K, n_test);
        # normalize to (n_test, K).
        if qa.shape[0] == len(self._ref_alphas) and qa.shape[1] != len(self._ref_alphas):
            qa = qa.T
        qa = np.sort(qa, axis=1)  # enforce non-crossing
        return np.stack(
            [interp_extrap(self._tau, self._ref_alphas, qa[r]) for r in range(qa.shape[0])], axis=0
        )

    def _trivial_quantiles(self, y_tr, n_test):
        """Feature-agnostic Gaussian reference N(mean(y_tr), std(y_tr))."""
        mu = float(np.mean(y_tr)) if len(y_tr) else 0.0
        sd = max(float(np.std(y_tr)) if len(y_tr) > 1 else 1.0, 1e-6)
        return np.tile(mu + sd * scipy_norm.ppf(self._tau), (n_test, 1))

    def _score_one(self, X_np: np.ndarray, y_np: np.ndarray, train_size: int) -> tuple[float, bool]:
        """Mean CRPS of the TabPFN reference for one dataset.

        Returns:
            (score, valid): valid is False when the dataset fell back to the
            feature-agnostic Gaussian floor (too few train rows, or a constant
            train target) — audit F7, matching RegretBaseline._score_one.
        """
        if not np.isfinite(y_np).all():
            return 0.0, False
        y_te = y_np[train_size:]
        y_tr = y_np[:train_size]
        cannot_fit = train_size < self.min_train_rows or float(np.std(y_tr)) < _MIN_TARGET_STD
        if cannot_fit:
            q = self._trivial_quantiles(y_tr, len(y_te))
            valid = False
        else:
            q = self._predict_quantiles(X_np[:train_size], y_tr, X_np[train_size:])
            valid = True
        return float(crps_scorer(q, y_te, self._tau).mean()), valid

    def __call__(self, batch: SyntheticBatch) -> Tensor:
        """Per-dataset TabPFN CRPS. Serial (TabPFN batches on-device internally).

        Also sets ``self.last_valid`` (B,) bool: False for any dataset that fell
        back to the feature-agnostic floor (audit F7).

        Args:
            batch: SyntheticBatch with X (B, T, H), y (B, T), train_sizes (B,).

        Returns:
            Per-dataset CRPS of shape (B,). No gradient.
        """
        train_size = int(batch.train_sizes.min().item())
        results = [
            self._score_one(
                batch.X[i].detach().cpu().numpy(), batch.y[i].detach().cpu().numpy(), train_size
            )
            for i in range(batch.X.shape[0])
        ]
        scores, valids = zip(*results, strict=True)
        self.last_valid = torch.tensor(valids, dtype=torch.bool)
        return torch.tensor(scores, dtype=torch.float32)
