from abc import ABC, abstractmethod
from collections.abc import Iterator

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

    @abstractmethod
    def parameters(self) -> Iterator[torch.nn.Parameter]:
        """Returns all model parameters (trainable and frozen).

        Returns:
            Iterator over all parameters.
        """

    @abstractmethod
    def trainable_parameters(self) -> Iterator[torch.nn.Parameter]:
        """Returns only parameters with requires_grad=True.

        Use this to construct optimizers and for clip_grad_norm_.
        After apply_lora(), returns only LoRA A/B matrices.
        Without LoRA, returns all unfrozen params (same as parameters()
        minus any internally frozen ones).

        Returns:
            Iterator over parameters with requires_grad=True.
        """
