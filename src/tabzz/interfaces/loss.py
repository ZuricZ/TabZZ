from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from .dataset import SyntheticBatch


class Loss(ABC):
    """Abstract base class for per-dataset loss functions.

    Implementations must return UNREDUCED per-dataset losses of shape (B,).
    This allows IS reweighting (Direction 1) to multiply importance weights
    directly onto per-dataset losses before any aggregation.
    """

    @abstractmethod
    def __call__(
        self,
        logits: torch.Tensor,   # (B, test_size, num_classes)
        batch: SyntheticBatch,
    ) -> torch.Tensor:
        """Compute per-dataset loss without reduction.

        Args:
            logits: Model output logits of shape (B, test_size, num_classes).
            batch: The SyntheticBatch whose test labels are the targets.

        Returns:
            Per-dataset scalar losses of shape (B,). No reduction is applied —
            the caller is responsible for weighting and aggregation.
        """
