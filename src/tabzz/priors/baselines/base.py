"""Baseline ABC and the dependency-light floors (oracle, EMA progress).

A `Baseline` estimates the attainable loss floor ℓ★(D) per dataset; `TiltedPrior`
subtracts it from the model loss to form the excess g_θ(D) = ℓ_θ(D) − ℓ★(D).

This module holds the abstract base plus the two baselines with no heavy
dependencies. Surrogate/GBDT references live in `sklearn_baseline` and `regret`.
"""

from abc import ABC, abstractmethod

import torch
from torch import Tensor

from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.interfaces.scoring import ScoringRule


class Baseline(ABC):
    """Estimates the attainable loss floor ℓ★(D) per dataset.

    Returns shape (B,): one non-negative value per dataset in the batch.
    Used by TiltedPrior to compute excess loss g_θ(D) = ℓ_θ(D) - ℓ★(D).

    Attributes:
        requires_proper_loss: True if this baseline is only valid when paired
            with a strictly proper scoring rule as the training loss. Set to
            True on RegretBaseline and OracleBaseline; False on others.
            TiltedPrior reads this to enforce the D1×D2 composability contract.
    """

    requires_proper_loss: bool = False

    @abstractmethod
    def __call__(self, batch: SyntheticBatch) -> Tensor:
        """Return (B,) floor estimates, no gradient."""


class OracleBaseline(Baseline):
    """Scoring-rule-aware oracle floor: the best achievable score under the true distribution.

    requires_proper_loss = True: regret = ℓ_θ − 0 is only interpretable as
    distance-from-optimal when ℓ is a proper scoring rule.

    For any (strictly) proper scoring rule, the oracle — a forecaster who knows
    the true predictive distribution — achieves the minimum possible expected
    score.  For normalised rules such as CRPS, this minimum is 0: scoring a
    point-mass prediction at the true y gives zero CRPS.

    `OracleBaseline` therefore returns **zeros** of shape (B,), giving an
    apples-to-apples regret when subtracted from the model's per-dataset loss:

        regret(D_i) = ℓ_θ(D_i) − 0 = ℓ_θ(D_i)

    The `scoring_rule` argument is stored for type-checking and future use
    (e.g. a non-zero oracle approximation from SCM forward samples in a later
    phase).  For Phase 0 the floor is always zero.

    Args:
        scoring_rule: A ScoringRule instance (e.g. CRPSLoss). Must be a
            normalised proper scoring rule so that the oracle score is 0.
    """

    requires_proper_loss: bool = True

    def __init__(self, scoring_rule: ScoringRule) -> None:
        self.scoring_rule = scoring_rule

    def __call__(self, batch: SyntheticBatch) -> Tensor:
        """Return zero oracle floor for every dataset in the batch.

        Args:
            batch: SyntheticBatch used only to determine batch size B.

        Returns:
            Tensor of shape (B,) filled with zeros. No gradient.
        """
        B = batch.X.shape[0]
        return torch.zeros(B, dtype=torch.float32, device=batch.X.device)


class SignalRegretBaseline(Baseline):
    """Signal-channel floor for decoupled signal regret.

    Under the accepted-bias decision (score the model's signal head against the
    realized noiseless label f_τ without subtracting the cause-identification
    floor), the signal floor is 0, so `TiltedPrior`'s excess `ℓ_θ − ℓ★` equals
    the signal regret CRPS(Q^f, f_τ) directly. Distinct from `OracleBaseline`
    (an observation-channel oracle) so the intent is explicit and a non-zero
    Rao-Blackwell floor can replace it later.

    requires_proper_loss = True: regret is only distance-from-optimal when the
    loss is a strictly proper scoring rule (SignalCRPS qualifies).

    Args:
        scoring_rule: The SignalCRPS used as the tilt loss (stored for the
            composition guard / future non-zero floors).
    """

    requires_proper_loss: bool = True

    def __init__(self, scoring_rule: ScoringRule) -> None:
        self.scoring_rule = scoring_rule

    def __call__(self, batch: SyntheticBatch) -> Tensor:
        """Return the zero signal floor for every dataset.

        Args:
            batch: SyntheticBatch (used only for batch size / device).

        Returns:
            Tensor of shape (B,) of zeros. No gradient.
        """
        B = batch.X.shape[0]
        return torch.zeros(B, dtype=torch.float32, device=batch.X.device)


class ProgressBaseline(Baseline):
    """Reward-free baseline: R = -Delta_t ℓ_θ(D) (negative loss drop, EMA-smoothed).

    Uses a batch-level EMA — no per-dataset tracking needed.
    Collapse-proof: pure-noise datasets sit flat at their noise floor (Delta_t ≈ 0);
    under-identified datasets are likewise flat. Both get near-zero reward.
    Requires no SCM internals and no surrogate model.
    """

    def __init__(self, ema_alpha: float = 0.05) -> None:
        self.ema_alpha = ema_alpha
        self._ema: float | None = None

    def update(self, current_mean_loss: float) -> None:
        """Call once per training step with the current batch mean loss.

        Args:
            current_mean_loss: Mean loss value for the current training step.
        """
        if self._ema is None:
            self._ema = current_mean_loss
        else:
            self._ema = (1 - self.ema_alpha) * self._ema + self.ema_alpha * current_mean_loss

    def __call__(self, batch: SyntheticBatch) -> Tensor:
        """Return constant baseline equal to the EMA (same value for all datasets).

        Args:
            batch: A SyntheticBatch used only to determine batch size B.

        Returns:
            Tensor of shape (B,) with the EMA value broadcast across all datasets,
            or zeros if update() has not been called yet.
        """
        if self._ema is None:
            return torch.zeros(batch.X.shape[0])
        B = batch.X.shape[0]
        return torch.full((B,), self._ema, dtype=torch.float32)
