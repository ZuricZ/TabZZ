from abc import ABC, abstractmethod
from typing import Protocol

import numpy as np
import torch
from scipy.stats import norm as scipy_norm
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neighbors import KNeighborsClassifier
from torch import Tensor

from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.interfaces.scoring import ScoringRule
from tabzz.losses.crps import crps_scorer

try:
    from catboost import CatBoostRegressor
    _HAS_CATBOOST = True
except ImportError:  # pragma: no cover - exercised only where catboost is absent
    _HAS_CATBOOST = False


class Baseline(ABC):
    """Estimates the attainable loss floor ℓ★(D) per dataset.

    Returns shape (B,): one non-negative value per dataset in the batch.
    Used by TiltedPrior to compute excess loss g_θ(D) = ℓ_θ(D) - ℓ★(D).

    Attributes:
        requires_proper_loss: True if this baseline is only valid when paired
            with a strictly proper scoring rule as the training loss. Set to
            True on RegretBaseline and OracleBaseline; False on others.
            TiltedPrior reads this to enforce the D1×D2 composability contract.
    """

    requires_proper_loss: bool = False

    @abstractmethod
    def __call__(self, batch: SyntheticBatch) -> Tensor:
        """Return (B,) floor estimates, no gradient."""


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


class OracleBaseline(Baseline):
    """Scoring-rule-aware oracle floor: the best achievable score under the true distribution.

    requires_proper_loss = True: regret = ℓ_θ − 0 is only interpretable as
    distance-from-optimal when ℓ is a proper scoring rule.

    For any (strictly) proper scoring rule, the oracle — a forecaster who knows
    the true predictive distribution — achieves the minimum possible expected
    score.  For normalised rules such as CRPS, this minimum is 0: scoring a
    point-mass prediction at the true y gives zero CRPS.

    `OracleBaseline` therefore returns **zeros** of shape (B,), giving an
    apples-to-apples regret when subtracted from the model's per-dataset loss:

        regret(D_i) = ℓ_θ(D_i) − 0 = ℓ_θ(D_i)

    The `scoring_rule` argument is stored for type-checking and future use
    (e.g. a non-zero oracle approximation from SCM forward samples in a later
    phase).  For Phase 0 the floor is always zero.

    Args:
        scoring_rule: A ScoringRule instance (e.g. CRPSLoss). Must be a
            normalised proper scoring rule so that the oracle score is 0.
    """

    requires_proper_loss: bool = True

    def __init__(self, scoring_rule: ScoringRule) -> None:
        self.scoring_rule = scoring_rule

    def __call__(self, batch: SyntheticBatch) -> Tensor:
        """Return zero oracle floor for every dataset in the batch.

        Args:
            batch: SyntheticBatch used only to determine batch size B.

        Returns:
            Tensor of shape (B,) filled with zeros. No gradient.
        """
        B = batch.X.shape[0]
        return torch.zeros(B, dtype=torch.float32, device=batch.X.device)


class RegretBaseline(Baseline):
    """GBDT reference baseline for regression regret (paper §4.1).

    requires_proper_loss = True: ℓ_θ − ℓ★ is only a valid regret when ℓ is
    the same proper scoring rule used to score the GBDT reference.

    Fits a GBDT per dataset, builds a Gaussian predictive distribution, scores it
    with the provided ScoringRule (typically CRPSLoss), and returns ℓ★ — the
    reference loss for regret g = ℓ_θ − ℓ★. A weak reference understates regret,
    so the default backend is CatBoost (strong out-of-the-box, no hyperopt) with
    ``RMSEWithUncertainty``, which yields a per-point (heteroscedastic) σ. The
    fallback is HistGradientBoostingRegressor with a global train-residual σ.

    Args:
        scoring_rule: A ScoringRule instance. Must support numpy scoring via
            crps_scorer for CPU-only evaluation.
        num_quantiles: Number of quantile levels at which to evaluate. Should
            match the head's num_quantiles.
        min_train_rows: Minimum training rows required; datasets with fewer are
            given a fallback score of 0.0 (oracle floor).
        backend: "auto" (CatBoost if installed, else HistGBR), "catboost", or
            "histgbr".
        iterations: Boosting iterations for the CatBoost backend.

    Raises:
        ValueError: If backend="catboost" but CatBoost is not installed.
    """

    requires_proper_loss: bool = True

    def __init__(
        self,
        scoring_rule: ScoringRule,
        num_quantiles: int = 999,
        min_train_rows: int = 8,
        backend: str = "auto",
        iterations: int = 200,
    ) -> None:
        self.scoring_rule = scoring_rule
        self.num_quantiles = num_quantiles
        self.min_train_rows = min_train_rows
        self.iterations = iterations
        if backend == "auto":
            backend = "catboost" if _HAS_CATBOOST else "histgbr"
        if backend == "catboost" and not _HAS_CATBOOST:
            raise ValueError("backend='catboost' but catboost is not installed")
        self.backend = backend
        self._tau = np.linspace(0.0, 1.0, num_quantiles + 2)[1:-1]  # (m,)

    def _fit_predict(self, X_tr, y_tr, X_te):
        """Fit the GBDT and return (mu, sigma) on the test split.

        Returns:
            mu: (test_size,) predicted mean.
            sigma: (test_size,) predictive std — per-point for CatBoost
                (RMSEWithUncertainty), a broadcast global scalar for HistGBR.
        """
        if self.backend == "catboost":
            model = CatBoostRegressor(
                iterations=self.iterations,
                loss_function="RMSEWithUncertainty",
                random_seed=0,
                verbose=False,
                allow_writing_files=False,
                thread_count=1,
            )
            model.fit(X_tr, y_tr)
            pred = np.asarray(model.predict(X_te))     # (test_size, 2): [mean, var]
            mu = pred[:, 0]
            sigma = np.sqrt(np.clip(pred[:, 1], 1e-12, None))
            return mu, np.maximum(sigma, 1e-6)

        gbdt = HistGradientBoostingRegressor(loss="squared_error")
        gbdt.fit(X_tr, y_tr)
        mu = gbdt.predict(X_te)
        sigma = max(float((y_tr - gbdt.predict(X_tr)).std()), 1e-6)
        return mu, np.full_like(mu, sigma)

    def __call__(self, batch: SyntheticBatch) -> Tensor:
        """Fit a GBDT per dataset, calibrate Gaussian quantiles, score with CRPS.

        For each dataset: fits the GBDT on the train split, predicts (μ, σ) on the
        test split, constructs Gaussian quantiles q_i = μ̂ + σ · Φ⁻¹(τ_i), and
        scores them with crps_scorer. Uses train_sizes.min() to split
        (CLAUDE.md invariant).

        Args:
            batch: SyntheticBatch with X (B, T, H), y (B, T), train_sizes (B,).

        Returns:
            Per-dataset CRPS of shape (B,). No gradient.
        """
        B = batch.X.shape[0]
        train_size = int(batch.train_sizes.min().item())
        scores = []

        for i in range(B):
            if train_size < self.min_train_rows:
                scores.append(0.0)
                continue

            X_np = batch.X[i].detach().cpu().numpy()
            y_np = batch.y[i].detach().cpu().numpy()

            mu, sigma = self._fit_predict(
                X_np[:train_size], y_np[:train_size], X_np[train_size:]
            )
            y_te = y_np[train_size:]

            # Gaussian quantiles: q_i = μ̂ + σ_i · Φ⁻¹(τ_i)
            q = mu[:, None] + sigma[:, None] * scipy_norm.ppf(self._tau)[None, :]
            crps_per_row = crps_scorer(q, y_te, self._tau)                 # (test_size,)
            scores.append(float(crps_per_row.mean()))

        return torch.tensor(scores, dtype=torch.float32)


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


def make_baseline(name: str, loss_fn=None) -> "Baseline":
    """Construct a Baseline by name.

    The D1×D2 seam: regret and oracle baselines require a proper scoring rule
    as the training loss (their ``requires_proper_loss`` is True). Pass the
    same ``loss_fn`` used for training so the reference and the model are
    scored on the same scale.

    Args:
        name: One of "progress", "surrogate", "regret", "oracle".
        loss_fn: The training loss (required for "regret" and "oracle").
            Must be a ScoringRule with is_strictly_proper=True.

    Returns:
        The constructed Baseline.

    Raises:
        ValueError: If name is unknown or loss_fn is missing/improper for
            regret/oracle baselines.
    """
    if name == "progress":
        return ProgressBaseline()
    if name == "surrogate":
        return SurrogateBaseline()
    if name in ("regret", "oracle"):
        if loss_fn is None:
            raise ValueError(
                f"Baseline '{name}' requires loss_fn (a ScoringRule). "
                "Pass the same loss used for training."
            )
        from tabzz.interfaces.scoring import ScoringRule
        if not (isinstance(loss_fn, ScoringRule) and loss_fn.is_strictly_proper):
            raise ValueError(
                f"Baseline '{name}' requires a strictly proper scoring rule. "
                f"Got {type(loss_fn).__name__} which is not. "
                "Use loss='crps' or switch to baseline='progress'."
            )
        if name == "oracle":
            return OracleBaseline(loss_fn)
        return RegretBaseline(loss_fn)
    raise ValueError(
        f"Unknown baseline '{name}'. Choose from: 'progress', 'surrogate', "
        "'regret', 'oracle'."
    )
