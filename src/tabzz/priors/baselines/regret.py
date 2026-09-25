"""GBDT reference floor for regression regret (paper, "Setup": the competitor reference).

`RegretBaseline` fits a gradient-boosted-tree reference per dataset, builds a
predictive distribution, and scores it with a proper scoring rule (typically
CRPS) to yield ℓ★ for the regret g = ℓ_θ − ℓ★. CatBoost (MultiQuantile) is the
default strong reference; a sklearn HistGBR Gaussian is the dependency-free
fallback when CatBoost is absent.
"""

import numpy as np
import torch
from scipy.stats import norm as scipy_norm
from sklearn.ensemble import HistGradientBoostingRegressor
from torch import Tensor

from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.interfaces.scoring import ScoringRule
from tabzz.losses.crps import crps_scorer

from .base import Baseline

try:
    from catboost import CatBoostRegressor

    _HAS_CATBOOST = True
except ImportError:  # pragma: no cover - exercised only where catboost is absent
    _HAS_CATBOOST = False

# Below this train-target std, CatBoost's MultiQuantile fit raises
# "All train targets are equal" — treat as unfittable and fall back to the
# Gaussian floor rather than crash on a degenerate (e.g. tilted-prior) draw.
_MIN_TARGET_STD = 1e-9


def interp_extrap(tau: np.ndarray, alphas: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Interpolate quantiles q(alphas) onto tau; extend both tails linearly (audit F18).

    Flat clamping beyond the outermost anchors understates tail spread and
    inflates the reference CRPS; linear extension from the two outermost
    anchors keeps the tails monotone (q is sorted) and assumption-light.
    Known limitation: linear tails still understate genuinely heavy tails
    (e.g. Student-t df=2 at τ=0.001 gives ≈-12.3 vs the true ≈-22.3).

    Args:
        tau: Target levels (m,).
        alphas: Anchor levels (K,), ascending, K >= 2.
        q: Anchor quantiles (K,), non-decreasing.

    Returns:
        (m,) quantiles.
    """
    out = np.interp(tau, alphas, q)
    lo, hi = tau < alphas[0], tau > alphas[-1]
    s_lo = (q[1] - q[0]) / (alphas[1] - alphas[0])
    s_hi = (q[-1] - q[-2]) / (alphas[-1] - alphas[-2])
    out[lo] = q[0] + s_lo * (tau[lo] - alphas[0])
    out[hi] = q[-1] + s_hi * (tau[hi] - alphas[-1])
    return out


class RegretBaseline(Baseline):
    """GBDT reference baseline for regression regret (paper, "Setup": the competitor reference).

    requires_proper_loss = True: ℓ_θ − ℓ★ is only a valid regret when ℓ is
    the same proper scoring rule used to score the GBDT reference.

    Fits a GBDT per dataset, builds a predictive distribution, scores it with the
    provided ScoringRule (typically CRPSLoss), and returns ℓ★ — the reference
    loss for regret g = ℓ_θ − ℓ★. A weak reference understates regret, so the
    default backend is CatBoost (strong out-of-the-box, no hyperopt). By default it
    fits ``RMSEWithUncertainty`` — a mean and a per-row variance — and scores the
    resulting Gaussian. ``catboost_loss="multiquantile"`` predicts quantiles directly
    (no Gaussian assumption) but costs ~K times more: at K=199 a single fit took
    ~1 min on 22 rows and several minutes on 180, which made the regret arm
    infeasible (128 fits per refresh).
    The HistGBR fallback is a point predictor, so it keeps a Gaussian calibrated
    from a global train-residual σ.

    Args:
        scoring_rule: A ScoringRule instance. Must support numpy scoring via
            crps_scorer for CPU-only evaluation.
        num_quantiles: Number of quantile levels at which to score (matches the
            head's num_quantiles); the reference quantiles are interpolated onto
            this grid.
        min_train_rows: Minimum training rows required; datasets with fewer are
            given a fallback score of 0.0 (oracle floor).
        backend: "auto" (CatBoost if installed, else HistGBR), "catboost", or
            "histgbr".
        iterations: Boosting iterations for the CatBoost backend.
        num_ref_quantiles: Number of MultiQuantile anchor levels the CatBoost
            reference fits (interpolated up to num_quantiles for scoring, with
            linear tail extrapolation beyond the outermost anchors — audit
            F18). Default 199: dense enough that the tails are close to the
            true extremes, while still far cheaper than fitting 999 quantile
            heads per tiny dataset.
        n_jobs: Worker processes for the per-dataset fits (they are independent).
            -1 = all cores (default); 1 = sequential. Each fit stays single-
            threaded, so results are identical and deterministic regardless.
        metric: Reward metric. "crps" (default) fits a MultiQuantile GBDT and
            scores CRPS — the strictly proper reward. "rmse" fits a single MSE
            GBDT and scores RMSE on the point prediction — much cheaper and
            benchmark-aligned, but a heuristic (RMSE is not strictly proper), so
            requires_proper_loss is False in that mode.
        catboost_loss: CatBoost reference form: "uncertainty" (default; Gaussian
            with per-row variance, one cheap fit) or "multiquantile"
            (``num_ref_quantiles`` anchor levels, ~K times slower).

    Raises:
        ValueError: If backend="catboost" but CatBoost is not installed.
    """

    # Below this batch size, joblib's worker/pickle overhead outweighs the gain,
    # so we fit sequentially (also keeps small unit-test batches fast).
    _min_parallel_batch: int = 8

    def __init__(
        self,
        scoring_rule: ScoringRule,
        num_quantiles: int = 999,
        min_train_rows: int = 8,
        backend: str = "auto",
        iterations: int = 200,
        num_ref_quantiles: int = 199,
        n_jobs: int = -1,
        metric: str = "crps",
        catboost_loss: str = "uncertainty",
    ) -> None:
        if metric not in ("crps", "rmse"):
            raise ValueError(f"metric must be 'crps' or 'rmse', got {metric!r}")
        if catboost_loss not in ("uncertainty", "multiquantile"):
            raise ValueError(
                f"catboost_loss must be 'uncertainty' or 'multiquantile', got {catboost_loss!r}"
            )
        self.catboost_loss = catboost_loss
        self.scoring_rule = scoring_rule
        self.num_quantiles = num_quantiles
        self.min_train_rows = min_train_rows
        self.iterations = iterations
        self.num_ref_quantiles = num_ref_quantiles
        self.n_jobs = n_jobs
        self.metric = metric
        # CRPS regret is strictly proper (D1×D2 theorem); RMSE regret is heuristic.
        self.requires_proper_loss = metric == "crps"
        if backend == "auto":
            backend = "catboost" if _HAS_CATBOOST else "histgbr"
        if backend == "catboost" and not _HAS_CATBOOST:
            raise ValueError("backend='catboost' but catboost is not installed")
        self.backend = backend
        self._tau = np.linspace(0.0, 1.0, num_quantiles + 2)[1:-1]  # (m,)
        # MultiQuantile anchor levels (interior; tails are interpolation-clamped).
        self._ref_alphas = np.linspace(0.0, 1.0, num_ref_quantiles + 2)[1:-1]

    def _predict_quantiles(self, X_tr, y_tr, X_te):
        """Fit the GBDT and return predicted test quantiles at self._tau.

        Returns:
            q: (test_size, num_quantiles) non-decreasing quantile predictions.
        """
        if self.backend == "catboost" and self.catboost_loss == "uncertainty":
            model = CatBoostRegressor(
                iterations=self.iterations,
                loss_function="RMSEWithUncertainty",
                random_seed=0,
                verbose=False,
                allow_writing_files=False,
                thread_count=1,
            )
            model.fit(X_tr, y_tr)
            pred = np.atleast_2d(np.asarray(model.predict(X_te)))  # (test_size, 2): mean, var
            sd = np.sqrt(np.maximum(pred[:, 1], 1e-12))
            return pred[:, :1] + sd[:, None] * scipy_norm.ppf(self._tau)[None, :]

        if self.backend == "catboost":
            alpha_str = ",".join(f"{a:.5f}" for a in self._ref_alphas)
            model = CatBoostRegressor(
                iterations=self.iterations,
                loss_function=f"MultiQuantile:alpha={alpha_str}",
                random_seed=0,
                verbose=False,
                allow_writing_files=False,
                thread_count=1,
            )
            model.fit(X_tr, y_tr)
            qa = np.atleast_2d(np.asarray(model.predict(X_te)))  # (test_size, K)
            qa = np.sort(qa, axis=1)  # enforce non-crossing
            # Interpolate each row from K anchors up to the full τ grid, extending
            # the <α_min / >α_max tails linearly rather than clamping them flat
            # (audit F18 — flat tails understate spread and inflate the reference
            # CRPS).
            q = np.stack(
                [interp_extrap(self._tau, self._ref_alphas, qa[r]) for r in range(qa.shape[0])],
                axis=0,
            )
            return q

        # HistGBR fallback: point predictor -> Gaussian from global residual σ.
        # σ is the out-of-fold residual std (cross_val_predict), not the in-sample
        # train residual — an in-sample σ is biased low by the GBDT fitting its own
        # train targets, which understates the reference's predictive spread and
        # inflates its CRPS score (audit F18's sibling bug for the HistGBR path).
        if len(y_tr) < 2:
            # No k-fold split is possible with fewer than 2 rows — a caller
            # configuring min_train_rows < 2 could otherwise reach cross_val_predict
            # with an invalid cv. Not a scorable reference either way, so raise and
            # let _score_one's except-block fall back to the trivial floor
            # (valid=False) instead of crashing.
            raise ValueError("HistGBR OOF sigma requires at least 2 training rows")
        from sklearn.model_selection import cross_val_predict

        gbdt = HistGradientBoostingRegressor(loss="squared_error")
        gbdt.fit(X_tr, y_tr)
        mu = gbdt.predict(X_te)
        k = max(2, min(5, len(y_tr) // 4))
        k = min(k, len(y_tr))  # guard: never ask cross_val_predict for more folds than rows
        oof = cross_val_predict(
            HistGradientBoostingRegressor(loss="squared_error"), X_tr, y_tr, cv=k
        )
        sigma = max(float((y_tr - oof).std()), 1e-6)
        return mu[:, None] + sigma * scipy_norm.ppf(self._tau)[None, :]

    def _trivial_quantiles(self, y_tr, n_test):
        """Feature-agnostic Gaussian reference N(mean(y_tr), std(y_tr)).

        Used when the train split is too small to fit the GBDT — a legitimate
        weak floor. (Returning 0.0 instead would claim a perfect reference, so
        every under-determined dataset would look maximally hard and the tilt
        would collapse onto noise — the failure mode in paper Remark 2.)
        """
        mu = float(np.mean(y_tr)) if len(y_tr) else 0.0
        sd = max(float(np.std(y_tr)) if len(y_tr) > 1 else 1.0, 1e-6)
        q_row = mu + sd * scipy_norm.ppf(self._tau)  # (m,)
        return np.tile(q_row, (n_test, 1))  # (n_test, m)

    def __call__(self, batch: SyntheticBatch) -> Tensor:
        """Fit a GBDT per dataset, predict quantiles, score with CRPS.

        For each dataset: fits the GBDT on the train split, predicts test-split
        quantiles (MultiQuantile for CatBoost; Gaussian for the HistGBR fallback),
        and scores them with crps_scorer. Uses train_sizes.min() to split
        (CLAUDE.md invariant). Also sets ``self.last_valid`` (B,) bool: False for
        any dataset that fell back to the feature-agnostic floor (audit F7), so
        callers (RegretReward) can zero the regret instead of treating the floor
        as a scorable reference.

        Args:
            batch: SyntheticBatch with X (B, T, H), y (B, T), train_sizes (B,).

        Returns:
            Per-dataset CRPS of shape (B,). No gradient.
        """
        B = batch.X.shape[0]
        train_size = int(batch.train_sizes.min().item())
        items = [
            (batch.X[i].detach().cpu().numpy(), batch.y[i].detach().cpu().numpy(), train_size)
            for i in range(B)
        ]
        # The per-dataset fits are independent, so parallelize across cores for
        # real-sized batches (each fit stays single-threaded → identical results).
        if self.n_jobs != 1 and B >= self._min_parallel_batch:
            from joblib import Parallel, delayed

            results = Parallel(n_jobs=self.n_jobs, backend="loky")(
                delayed(self._score_one)(*it) for it in items
            )
        else:
            results = [self._score_one(*it) for it in items]
        scores, valids = zip(*results, strict=True)
        self.last_valid = torch.tensor(valids, dtype=torch.bool)
        return torch.tensor(scores, dtype=torch.float32)

    def _score_one(self, X_np: np.ndarray, y_np: np.ndarray, train_size: int) -> tuple[float, bool]:
        """Reference score for one dataset — the single hook for the reward form.

        Fits the GBDT reference on the train split, predicts test quantiles, and
        returns their mean CRPS. This is the one place to change the reward: e.g.
        collapsing CRPS to MAE would fit a single median predictor here and return
        mean ``|y − median|`` (the τ=0.5 pinball) instead of the CRPS over the
        MultiQuantile anchors.

        Args:
            X_np: Full-sequence features (T, H).
            y_np: Full-sequence targets (T,).
            train_size: Number of leading rows used as the train split.

        Returns:
            (score, valid): mean reference CRPS (or RMSE) over the test rows, and
            whether the reference could actually be fit (audit F7 — a floor path
            is not a scorable reference and must not silently masquerade as one).
        """
        if not np.isfinite(y_np).all():
            return 0.0, False
        y_te = y_np[train_size:]
        y_tr = y_np[:train_size]
        cannot_fit = train_size < self.min_train_rows or float(np.std(y_tr)) < _MIN_TARGET_STD
        if self.metric == "rmse":
            if cannot_fit:
                pred = np.full(len(y_te), float(np.mean(y_tr)) if train_size else 0.0)
                valid = False
            else:
                try:
                    pred = self._predict_point(X_np[:train_size], y_tr, X_np[train_size:])
                    valid = True
                except Exception:  # noqa: BLE001 — degenerate fit → mean floor (see below)
                    pred = np.full(len(y_te), float(np.mean(y_tr)))
                    valid = False
            return float(np.sqrt(np.mean((y_te - pred) ** 2))), valid
        if cannot_fit:
            # Too few train rows, or a (near-)constant train target — CatBoost's
            # MultiQuantile fit cannot handle either — feature-agnostic Gaussian floor.
            q = self._trivial_quantiles(y_tr, len(y_te))
            valid = False
        else:
            try:
                q = self._predict_quantiles(X_np[:train_size], y_tr, X_np[train_size:])
                valid = True
            except Exception:  # noqa: BLE001 — any degenerate GBDT fit that slips past
                # the std guard (e.g. CatBoost "All train targets are equal" on values
                # whose std exceeds _MIN_TARGET_STD only by float noise) → Gaussian floor.
                q = self._trivial_quantiles(y_tr, len(y_te))
                valid = False
        return float(crps_scorer(q, y_te, self._tau).mean()), valid

    def _predict_point(self, X_tr, y_tr, X_te):
        """Fit a single MSE GBDT and return the point (mean) prediction on X_te.

        Cheap counterpart to _predict_quantiles: one regression instead of a
        MultiQuantile fit. Used only in metric="rmse" mode.

        Returns:
            Point predictions, shape (test_size,).
        """
        if self.backend == "catboost":
            model = CatBoostRegressor(
                iterations=self.iterations,
                loss_function="RMSE",
                random_seed=0,
                verbose=False,
                allow_writing_files=False,
                thread_count=1,
            )
            model.fit(X_tr, y_tr)
            return np.asarray(model.predict(X_te))
        gbdt = HistGradientBoostingRegressor(loss="squared_error")
        gbdt.fit(X_tr, y_tr)
        return gbdt.predict(X_te)
