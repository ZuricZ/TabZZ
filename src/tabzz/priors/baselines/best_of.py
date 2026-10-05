"""Best-of-baselines reference: per dataset, the lowest loss among several references.

RTFM (arXiv 2512.03307) rewards regret against the best of a set of baselines; this is the
regression/CRPS form of that reference.
"""

import torch
from torch import Tensor

from tabzz.interfaces.dataset import SyntheticBatch

from .base import Baseline


class BestOfBaseline(Baseline):
    """Element-wise minimum over references that are valid for each dataset.

    A component without ``last_valid`` counts as valid everywhere. A dataset is valid if
    any component is valid for it; its reference is the minimum over the valid ones.

    Args:
        baselines: The component references, scored on the same rule.
    """

    requires_proper_loss = True

    def __init__(self, baselines: list[Baseline]) -> None:
        if not baselines:
            raise ValueError("BestOfBaseline needs at least one baseline")
        self.baselines = baselines

    def __call__(self, batch: SyntheticBatch) -> Tensor:
        """(B,) best reference loss; sets ``last_valid``."""
        scores, valids = [], []
        for b in self.baselines:
            s = b(batch).float()
            v = getattr(b, "last_valid", None)
            scores.append(s)
            valids.append(torch.ones_like(s, dtype=torch.bool) if v is None else v.bool())
        S, V = torch.stack(scores), torch.stack(valids)
        masked = torch.where(V, S, torch.full_like(S, float("inf")))
        best = masked.min(0).values
        self.last_valid = V.any(0)
        return torch.where(self.last_valid, best, torch.zeros_like(best))
