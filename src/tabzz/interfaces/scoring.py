from typing import Protocol, runtime_checkable

import torch

from .dataset import SyntheticBatch


@runtime_checkable
class ScoringRule(Protocol):
    """A proper scoring rule usable as both training loss and tilt reward.

    The D1×D2 unification seam (paper §7): the training loss and the tilt reward
    must be the *same* proper rule for regret to mean distance-from-optimal.
    Structurally identical to the `Loss` call signature, plus a propriety flag.

    Attributes:
        is_strictly_proper: True iff the rule is a strictly proper scoring rule.
            The D1×D2 composition guard requires this for CRPS-style rewards.
    """

    is_strictly_proper: bool

    def __call__(
        self, prediction: torch.Tensor, batch: SyntheticBatch
    ) -> torch.Tensor:
        """Score per-dataset, unreduced.

        Args:
            prediction: Model output (class logits or quantiles), leading dim B.
            batch: The SyntheticBatch whose test targets are scored.

        Returns:
            Per-dataset scores of shape (B,). No reduction.
        """
        ...
