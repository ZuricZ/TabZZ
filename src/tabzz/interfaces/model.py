from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from .dataset import SyntheticBatch


class Model(ABC):
    """Abstract base class for in-context learning models.

    A Model consumes a SyntheticBatch and produces logits for test rows.
    The model is responsible for splitting each dataset at train_sizes[i]
    internally before performing the forward pass.
    """

    @abstractmethod
    def forward_train(self, batch: SyntheticBatch) -> torch.Tensor:
        """Forward pass in training mode.

        Args:
            batch: A SyntheticBatch containing both train and test rows.
                Each dataset i is split internally at train_sizes[i].

        Returns:
            Logits of shape (B, test_size, num_classes).
        """
