"""Model-side strategies that turn a task split into predicted test quantiles.

Two modes, one interface:

* :class:`InContextPredictor` — the released (or a loaded) checkpoint fits the
  context on the train rows and predicts test quantiles in a single forward pass.
* :class:`FinetunePredictor` — a fresh model is real-data finetuned on the
  train/validation rows first (see :mod:`.finetune`), then predicts.

Both return the same object — test-row quantiles at the harness tau grid — so the
runner scores them identically. Tests inject their own lightweight predictor.
"""

from typing import Protocol

import numpy as np
import torch

from tabzz.config.base import ModelConfig
from tabzz.eval.tabarena.finetune import FinetuneConfig, finetune_on_task
from tabzz.eval.tabarena.loader import Split
from tabzz.interfaces.dataset import SyntheticBatch


class Predictor(Protocol):
    """Strategy mapping one preprocessed split to test-row quantiles."""

    def predict(
        self,
        X_num: np.ndarray,
        y_std: np.ndarray,
        split: Split,
        test_batch: SyntheticBatch,
    ) -> np.ndarray:
        """Return test quantiles of shape (n_test, num_quantiles)."""
        ...


class InContextPredictor:
    """Wrap a :class:`RealTabICLRegressor` for single-pass in-context prediction.

    Args:
        regressor: A RealTabICLRegressor (released or checkpoint-loaded).
    """

    def __init__(self, regressor) -> None:
        self.regressor = regressor

    def predict(
        self,
        X_num: np.ndarray,
        y_std: np.ndarray,
        split: Split,
        test_batch: SyntheticBatch,
    ) -> np.ndarray:
        """Predict test quantiles by fitting the context on the train rows."""
        return self.regressor.predict_quantiles(test_batch)[0]


class FinetunePredictor:
    """Real-data finetune per task, then predict test quantiles.

    Args:
        model_cfg: Model configuration (task forced to regression in finetuning).
        ft_cfg: Finetuning hyperparameters. Defaults to :class:`FinetuneConfig`.
        device: Torch device string.
        seed: RNG seed for the per-step context/target partition.
    """

    def __init__(
        self,
        model_cfg: ModelConfig,
        ft_cfg: FinetuneConfig | None = None,
        device: str = "cpu",
        seed: int = 0,
    ) -> None:
        self.model_cfg = model_cfg
        self.ft_cfg = ft_cfg or FinetuneConfig()
        self.device = device
        self.seed = seed

    def predict(
        self,
        X_num: np.ndarray,
        y_std: np.ndarray,
        split: Split,
        test_batch: SyntheticBatch,
    ) -> np.ndarray:
        """Finetune on (train, val), then predict test quantiles."""
        gen = torch.Generator().manual_seed(self.seed + int(split.repeat) * 31 + int(split.fold))
        model = finetune_on_task(
            self.model_cfg,
            X_num,
            y_std,
            split.train_idx,
            split.val_idx,
            device=self.device,
            cfg=self.ft_cfg,
            generator=gen,
        )
        model.eval()
        with torch.no_grad():
            q = model.forward_train(test_batch)  # (1, n_test, m)
        return q[0].detach().cpu().numpy()
