"""Shared test fixtures: a fast regression mock prior and a tiny model."""

import torch

from tabzz.adapters.tabicl_model import TabICLModel
from tabzz.config.base import ModelConfig
from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.interfaces.prior import Prior


class RegressionMockPrior(Prior):
    """Random regression batches with float targets; no SCM, no log_prob.

    Args:
        batch_size: Default datasets per batch (read by schemes).
        max_features: Feature width H.
        seq_len: Rows per dataset T.
        train_frac: Fraction of rows used as context.
        constant_y: If True, every target is 0.0 (a degenerate dataset).
    """

    def __init__(
        self,
        batch_size: int = 2,
        max_features: int = 5,
        seq_len: int = 32,
        train_frac: float = 0.5,
        constant_y: bool = False,
    ) -> None:
        self.batch_size = batch_size
        self.max_features = max_features
        self.seq_len = seq_len
        self.train_frac = train_frac
        self.constant_y = constant_y
        self.calls = 0

    def sample(self, batch_size: int, *, generator: torch.Generator) -> SyntheticBatch:
        """Draw one random regression batch.

        Args:
            batch_size: Number of datasets.
            generator: Torch RNG.

        Returns:
            A regression SyntheticBatch.
        """
        self.calls += 1
        B, T, H = batch_size, self.seq_len, self.max_features
        n = int(T * self.train_frac)
        X = torch.rand(B, T, H, generator=generator)
        y = torch.zeros(B, T) if self.constant_y else torch.rand(B, T, generator=generator)
        return SyntheticBatch(
            X=X,
            y=y,
            d=torch.full((B,), H, dtype=torch.long),
            seq_lens=torch.full((B,), T, dtype=torch.long),
            train_sizes=torch.full((B,), n, dtype=torch.long),
            task="regression",
        )


def tiny_regression_model(lora_rank: int = 0) -> TabICLModel:
    """Build the tiny from-scratch regression TabICL on CPU.

    Args:
        lora_rank: LoRA rank (0 disables LoRA).

    Returns:
        A TabICLModel.
    """
    cfg = ModelConfig.tiny()
    cfg.task = "regression"
    cfg.lora_rank = lora_rank
    return TabICLModel(cfg, device="cpu")
