"""Replay the pretraining prior while post-training on real data.

Continued training on a small real-data pool makes the released model worse on
unseen tasks (G2: validation loss rises from step 0). Mixing batches from the
synthetic prior the model was pretrained on is the standard remedy against that
forgetting.

Each batch comes whole from one source. Mixing inside a batch would break the
``train_sizes.min()`` split: the real datasets would lose context rows to the
smallest synthetic train size.
"""

import torch

from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.interfaces.prior import Prior


class ReplayPrior(Prior):
    """Draw each batch from ``real`` or ``synthetic`` with a seeded coin flip.

    Args:
        real: The real-data prior being post-trained on.
        synthetic: The pretraining (synthetic) prior to replay.
        synthetic_frac: Probability that a batch is synthetic.

    Raises:
        ValueError: If ``synthetic_frac`` is outside [0, 1].
    """

    def __init__(self, real: Prior, synthetic: Prior, synthetic_frac: float = 0.5) -> None:
        if not 0.0 <= synthetic_frac <= 1.0:
            raise ValueError(f"synthetic_frac must be in [0, 1], got {synthetic_frac}")
        self.real = real
        self.synthetic = synthetic
        self.synthetic_frac = synthetic_frac
        self.last_source: str | None = None

    @property
    def batch_size(self) -> int:
        """Datasets per batch (the real prior's), read by the training scheme."""
        return int(self.real.batch_size)

    @property
    def device(self):
        """Device of the real prior's batches."""
        return self.real.device

    def sample(self, batch_size: int, *, generator: torch.Generator) -> SyntheticBatch:
        """Sample one homogeneous batch from the chosen source.

        Args:
            batch_size: Datasets in the batch.
            generator: Seeded RNG; one uniform draw picks the source.

        Returns:
            The chosen source's batch.
        """
        synthetic = float(torch.rand((), generator=generator)) < self.synthetic_frac
        self.last_source = "synthetic" if synthetic else "real"
        source = self.synthetic if synthetic else self.real
        return source.sample(batch_size, generator=generator)
