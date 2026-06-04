from __future__ import annotations

import torch

from tabzz.interfaces.prior import Prior
from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.config.base import PriorConfig

# vendored TabICL import — only adapters/ may import from third_party
from tabicl.prior._dataset import PriorDataset


class TabICLPrior(Prior):
    """Adapter: wraps TabICL's PriorDataset to the Prior interface.

    PriorDataset.get_batch() returns (X, y, d, seq_lens, train_sizes).
    We wrap this 5-tuple into SyntheticBatch and thread the torch.Generator
    through torch's global state (PriorDataset does not accept a generator
    directly, so we seed before each call using the generator's current state).
    """

    def __init__(self, cfg: PriorConfig, device: str = "cpu") -> None:
        """Initialize the TabICLPrior adapter.

        Args:
            cfg: Prior configuration hyperparameters.
            device: Torch device string, e.g. "cpu" or "cuda".
        """
        self._dataset = PriorDataset(
            prior_type=cfg.prior_type,
            batch_size=cfg.batch_size,
            batch_size_per_gp=cfg.batch_size_per_gp,
            min_features=cfg.min_features,
            max_features=cfg.max_features,
            max_classes=cfg.max_classes,
            max_seq_len=cfg.max_seq_len,
            min_train_size=cfg.min_train_size,
            max_train_size=cfg.max_train_size,
            device=device,
        )

    def sample(self, batch_size: int, *, generator: torch.Generator) -> SyntheticBatch:
        """Sample a batch of synthetic datasets from the TabICL prior.

        Seeds global torch state from the generator before calling
        PriorDataset.get_batch(), since PriorDataset does not accept a
        generator directly.

        Args:
            batch_size: Number of datasets to sample.
            generator: PyTorch random number generator for reproducibility.

        Returns:
            A SyntheticBatch with tensors of shape (batch_size, T, H).
        """
        # Seed the global torch state from the generator so prior sampling is
        # deterministic when the same generator state is presented.
        torch.manual_seed(int(generator.initial_seed()) ^ batch_size)
        X, y, d, seq_lens, train_sizes = self._dataset.get_batch(batch_size)
        return SyntheticBatch(
            X=X.float(),
            y=y.long(),
            d=d.long(),
            seq_lens=seq_lens.long(),
            train_sizes=train_sizes.long(),
        )
