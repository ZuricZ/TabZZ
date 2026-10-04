"""Mixture over generator families, one family per batch (spec F0 reshape_family).

Sampling a whole batch from one family keeps every batch shape-homogeneous
(shared T, train size, feature padding) — mixing families inside a batch would
need cross-family padding. The FamilyMixtureAdversary sets ``logits``.
"""

import torch
from torch import Tensor

from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.interfaces.prior import Prior


class FamilyMixturePrior(Prior):
    """Sample each batch from one family drawn with probabilities softmax(logits).

    Args:
        families: Mapping family name -> Prior. Order defines ``names``.

    Raises:
        ValueError: If ``families`` is empty.
    """

    def __init__(self, families: dict[str, Prior]) -> None:
        if not families:
            raise ValueError("FamilyMixturePrior needs at least one family")
        self.families = families
        self.names = list(families)
        self.logits: Tensor = torch.zeros(len(self.names))
        self.last_family: str | None = None
        first = families[self.names[0]]
        self.batch_size = getattr(first, "batch_size", 16)

    @property
    def device(self):
        """Device of the first family's batches (mirrors ``ReplayPrior.device``)."""
        return self.families[self.names[0]].device

    def probs(self) -> Tensor:
        """Current family probabilities, shape (K,)."""
        return torch.softmax(self.logits.detach().float(), dim=0)

    def sample(self, batch_size: int, *, generator: torch.Generator) -> SyntheticBatch:
        """Draw a family, then a batch from it.

        Args:
            batch_size: Datasets per batch.
            generator: Torch RNG.

        Returns:
            The family's SyntheticBatch; ``last_family`` records the family.
        """
        k = int(torch.multinomial(self.probs(), 1, generator=generator).item())
        self.last_family = self.names[k]
        return self.families[self.last_family].sample(batch_size, generator=generator)
