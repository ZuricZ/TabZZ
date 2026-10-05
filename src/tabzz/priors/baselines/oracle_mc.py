"""Cause-conditional oracle reference for the synthetic tilt (design 2026-09-27, §3)."""

import torch
from torch import Tensor

from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.interfaces.scoring import ScoringRule
from tabzz.losses.crps import crps_ensemble

from .base import Baseline


class OracleMCBaseline(Baseline):
    """ℓ_orc: fair ensemble CRPS of the generator's own re-draws of y, per dataset.

    Needs ``batch.y_oracle`` (``PriorConfig.oracle_samples > 0``). A dataset with any
    non-finite oracle draw or target on its test rows is invalid: its reference is 0 and
    ``last_valid`` is False, so RegretReward gives it g = 0.

    Args:
        scoring_rule: The training scoring rule (CRPS); kept for the propriety contract.
    """

    requires_proper_loss: bool = True

    def __init__(self, scoring_rule: ScoringRule) -> None:
        self.scoring_rule = scoring_rule
        self.last_valid: Tensor | None = None

    def __call__(self, batch: SyntheticBatch) -> Tensor:
        """Score the test rows of every dataset against its oracle ensemble.

        Args:
            batch: Batch whose ``y_oracle`` holds (B, T, M) oracle draws.

        Returns:
            (B,) reference CRPS; 0 for invalid datasets.

        Raises:
            ValueError: If the batch carries no oracle draws.
        """
        if batch.y_oracle is None:
            raise ValueError(
                "OracleMCBaseline needs oracle draws: use the synthetic prior with "
                "PriorConfig.oracle_samples > 0"
            )
        n = int(batch.train_sizes.min().item())
        y = batch.y[:, n:]
        ens = batch.y_oracle[:, n:].to(y.device)
        valid = (torch.isfinite(ens).all(dim=-1) & torch.isfinite(y)).all(dim=-1)
        score = crps_ensemble(torch.nan_to_num(ens), torch.nan_to_num(y)).mean(dim=-1)
        self.last_valid = valid
        return torch.where(valid, score, torch.zeros_like(score)).detach()
