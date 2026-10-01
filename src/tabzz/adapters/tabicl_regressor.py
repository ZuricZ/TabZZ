import numpy as np
import torch

# vendored TabICL import — only adapters/ may import from third_party
from tabicl._sklearn.regressor import TabICLRegressor
from torch import Tensor

from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.losses.crps import crps_scorer


class RealTabICLRegressor:
    """Adapter: the real pretrained TabICL v2 regressor, inference only.

    Loads the public ``tabicl-regressor-v2`` checkpoint (downloaded from Hugging
    Face on first use) via TabICL's sklearn-style wrapper and scores per-dataset
    CRPS on a :class:`SyntheticBatch`. The output has the same shape as a
    :class:`Baseline`, so the real checkpoint can be compared head-to-head with
    ``RegretBaseline`` (CatBoost) to locate the tilted region (datasets where the
    real model loses to a GBDT).

    This is pure inference — TabICL is an in-context model, so ``fit`` only stores
    the context; no gradient training happens.

    Args:
        device: Torch device string ("cuda" / "cpu").
        n_estimators: Ensemble size (lower = faster, slightly noisier).
        num_quantiles: Quantile grid for CRPS scoring (matches the loss).
        num_ref_quantiles: Anchor quantile levels requested from the model, then
            interpolated up to num_quantiles for scoring.
        min_train_rows: Datasets with fewer train rows score the trivial Gaussian
            floor (the model needs some context).
        reuse_model: Load the checkpoint on the first ``fit`` only. Upstream rebuilds
            and reloads the network on every ``fit`` (~1 s), which dominates many
            small refits (e.g. predictive resampling).
        **reg_kwargs: Extra kwargs forwarded to TabICLRegressor (e.g.
            checkpoint_version, model_path, allow_auto_download).
    """

    def __init__(
        self,
        device: str = "cpu",
        n_estimators: int = 2,
        num_quantiles: int = 999,
        num_ref_quantiles: int = 99,
        min_train_rows: int = 8,
        reuse_model: bool = False,
        **reg_kwargs,
    ) -> None:
        self.num_quantiles = num_quantiles
        self.min_train_rows = min_train_rows
        self._tau = np.linspace(0.0, 1.0, num_quantiles + 2)[1:-1]
        self._alphas = np.linspace(0.0, 1.0, num_ref_quantiles + 2)[1:-1]
        reg_kwargs.setdefault("allow_auto_download", True)
        self._reg = TabICLRegressor(n_estimators=n_estimators, device=device, **reg_kwargs)
        if reuse_model:
            load = self._reg._load_model

            def _load_once() -> None:
                if not hasattr(self._reg, "model_"):
                    load()

            self._reg._load_model = _load_once

    def _trivial(self, y_tr, n_test):
        from scipy.stats import norm

        mu = float(np.mean(y_tr)) if len(y_tr) else 0.0
        sd = max(float(np.std(y_tr)) if len(y_tr) > 1 else 1.0, 1e-6)
        return np.tile(mu + sd * norm.ppf(self._tau), (n_test, 1))

    def _quantiles_for(self, X: np.ndarray, y: np.ndarray, train_size: int) -> np.ndarray:
        """Predicted test-row quantiles at self._tau for one dataset.

        Args:
            X: Full-sequence features (T, H).
            y: Full-sequence targets (T,).
            train_size: Number of leading rows used as the in-context context.

        Returns:
            Quantiles of shape (n_test, num_quantiles), non-decreasing per row.
        """
        y_te = y[train_size:]
        if train_size < self.min_train_rows:
            return self._trivial(y[:train_size], len(y_te))
        self._reg.fit(X[:train_size], y[:train_size])
        qa = np.atleast_2d(
            np.asarray(
                self._reg.predict(
                    X[train_size:], output_type="quantiles", alphas=list(self._alphas)
                )
            )
        )
        # Normalize orientation to (n_test, n_alphas).
        if qa.shape[0] == len(self._alphas) and qa.shape[1] != len(self._alphas):
            qa = qa.T
        qa = np.sort(qa, axis=1)
        return np.stack(
            [np.interp(self._tau, self._alphas, qa[r]) for r in range(qa.shape[0])],
            axis=0,
        )

    def predict_quantiles(self, batch: SyntheticBatch) -> list[np.ndarray]:
        """Per-dataset predicted test quantiles.

        Args:
            batch: SyntheticBatch with X (B, T, H), y (B, T), train_sizes (B,).

        Returns:
            List of length B; entry i has shape (n_test_i, num_quantiles).
        """
        train_size = int(batch.train_sizes.min().item())
        out = []
        for i in range(batch.X.shape[0]):
            X = batch.X[i].detach().cpu().numpy()
            y = batch.y[i].detach().cpu().numpy()
            out.append(self._quantiles_for(X, y, train_size))
        return out

    def crps(self, batch: SyntheticBatch) -> Tensor:
        """Per-dataset CRPS of the real TabICL v2 regressor.

        Args:
            batch: SyntheticBatch with X (B, T, H), y (B, T), train_sizes (B,).

        Returns:
            Per-dataset CRPS of shape (B,). No gradient.
        """
        train_size = int(batch.train_sizes.min().item())
        scores = []
        for i in range(batch.X.shape[0]):
            y = batch.y[i].detach().cpu().numpy()
            q = self._quantiles_for(batch.X[i].detach().cpu().numpy(), y, train_size)
            scores.append(float(crps_scorer(q, y[train_size:], self._tau).mean()))
        return torch.tensor(scores, dtype=torch.float32)
