from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from .dataset import SyntheticBatch


class Prior(ABC):
    """Abstract base class for dataset priors p_phi(D).

    A Prior generates batches of synthetic datasets used for meta-training.
    Optionally exposes log_prob for REINFORCE-based phi shaping.
    """

    @abstractmethod
    def sample(
        self, batch_size: int, *, generator: torch.Generator
    ) -> SyntheticBatch:
        """Sample a batch of synthetic datasets.

        Args:
            batch_size: Number of datasets to sample.
            generator: PyTorch random number generator for reproducibility.

        Returns:
            A SyntheticBatch of shape (batch_size, T, H).
        """

    def log_prob(self, batch: SyntheticBatch) -> torch.Tensor:
        """Log p_phi(D) per dataset, shape (B,).

        Not implemented for all priors. Required only for REINFORCE-based
        phi shaping.

        Args:
            batch: A SyntheticBatch produced by this prior.

        Returns:
            Per-dataset log-probabilities of shape (B,).

        Raises:
            NotImplementedError: If the prior does not expose tractable
                log-probs. Use ProgressBaseline or SurrogateBaseline instead
                of REINFORCE.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not expose log_prob. "
            "Use ProgressBaseline or SurrogateBaseline instead of REINFORCE."
        )
