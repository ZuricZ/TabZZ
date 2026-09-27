"""Reward strategies for the D1 tilt (spec F0).

A Reward scores a batch per dataset. `differentiable` declares whether a
gradient can flow from the reward to the generated data — a pathwise adversary
(APT-style) needs one. GBDT/TabPFN regret is not differentiable in the data.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
from torch import Tensor

from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.interfaces.loss import Loss
from tabzz.interfaces.model import Model
from tabzz.interfaces.scoring import ScoringRule
from tabzz.utils.batch_rows import detach_batch


@dataclass
class RewardOut:
    """Per-dataset reward.

    Attributes:
        g: (B,) detached reward; 0 where ``valid`` is False.
        valid: (B,) bool; False marks an unscorable (degenerate) dataset.
        ref: (B,) reference score ℓ★ (RegretReward only), or None.
    """

    g: Tensor
    valid: Tensor
    ref: Tensor | None = None


class Reward(ABC):
    """Scores datasets for the tilt. Subclasses set ``differentiable``."""

    differentiable: bool = False

    @abstractmethod
    def __call__(self, model: Model, batch: SyntheticBatch) -> RewardOut:
        """Score ``batch`` under no_grad. The caller sets the model's mode.

        Args:
            model: The ICL model.
            batch: Batch whose query rows are scored.

        Returns:
            RewardOut with detached g.
        """

    def objective(self, model: Model, batch: SyntheticBatch) -> Tensor:
        """Differentiable per-dataset objective for a pathwise adversary.

        Args:
            model: The ICL model (its params are frozen by the caller).
            batch: A batch whose X/y may carry grad to generator parameters.

        Returns:
            (B,) tensor with grad.

        Raises:
            NotImplementedError: If the reward is not differentiable.
        """
        raise NotImplementedError(f"{type(self).__name__} is not differentiable")

    def observe(self, mean_loss: float) -> None:  # noqa: B027
        """Receive the batch-mean training loss after each θ step.

        Optional hook: default no-op, since only rewards with an internal
        moving reference (e.g. RegretReward's baseline) need it.

        Args:
            mean_loss: Unweighted mean per-dataset loss of the step.
        """

    def state_dict(self) -> dict:
        """Running state a mid-run checkpoint must keep. Default: stateless."""
        return {}

    def load_state_dict(self, state: dict) -> None:  # noqa: B027
        """Restore :meth:`state_dict` output. Default: no-op.

        Args:
            state: Output of :meth:`state_dict`.
        """


class RegretReward(Reward):
    """g = ℓ_θ − ℓ★ (clamped ≥ 0) against a reference Baseline.

    Args:
        loss_fn: The training scoring rule (scores the model side).
        baseline: Reference floor ℓ★. If it exposes ``last_valid`` after a call,
            invalid datasets get g = 0 (audit F7). If it exposes ``update``
            (ProgressBaseline), ``observe`` drives it (audit F9).
        clamp: Clamp g at 0. Defaults to True.

    Raises:
        TypeError: If the baseline requires a strictly proper loss and
            ``loss_fn`` is not one (D1×D2 composability contract).
    """

    differentiable = False

    def __init__(self, loss_fn: Loss, baseline, clamp: bool = True) -> None:
        if getattr(baseline, "requires_proper_loss", False):
            if not (isinstance(loss_fn, ScoringRule) and loss_fn.is_strictly_proper):
                raise TypeError(
                    f"{type(baseline).__name__} requires a strictly proper scoring "
                    f"rule as loss_fn (D1×D2 composability contract). "
                    f"Got {type(loss_fn).__name__}. "
                    "Use CRPSLoss, or switch to ProgressBaseline for non-proper losses."
                )
        self.loss_fn = loss_fn
        self.baseline = baseline
        self.clamp = clamp

    def __call__(self, model: Model, batch: SyntheticBatch) -> RewardOut:
        """Model loss minus reference loss, per dataset (see class docstring)."""
        b = detach_batch(batch)
        with torch.no_grad():
            ell = self.loss_fn(model.forward_train(b), b).detach()
        ref = self.baseline(b).to(ell.device)
        g = ell - ref
        if self.clamp:
            g = g.clamp(min=0.0)
        valid = getattr(self.baseline, "last_valid", None)
        valid = (
            torch.ones_like(g, dtype=torch.bool) if valid is None else valid.to(g.device).bool()
        )
        g = torch.where(valid, g, torch.zeros_like(g))
        return RewardOut(g=g.detach(), valid=valid, ref=ref.detach())

    def observe(self, mean_loss: float) -> None:
        """Forward the step loss to a progress-style baseline, if any."""
        update = getattr(self.baseline, "update", None)
        if callable(update):
            update(mean_loss)

    def state_dict(self) -> dict:
        """The reference's running state (e.g. ProgressBaseline's EMA)."""
        get = getattr(self.baseline, "state_dict", None)
        return {"baseline": get()} if callable(get) else {}

    def load_state_dict(self, state: dict) -> None:
        """Restore the reference's running state."""
        if "baseline" in state:
            self.baseline.load_state_dict(state["baseline"])


class RawLossReward(Reward):
    """g = ℓ_θ (no reference). Differentiable in the data — APT's reward.

    Args:
        loss_fn: The scoring rule.
    """

    differentiable = True

    def __init__(self, loss_fn: Loss) -> None:
        self.loss_fn = loss_fn

    def __call__(self, model: Model, batch: SyntheticBatch) -> RewardOut:
        """Raw per-dataset loss under no_grad."""
        b = detach_batch(batch)
        with torch.no_grad():
            g = self.loss_fn(model.forward_train(b), b).detach()
        return RewardOut(g=g, valid=torch.ones_like(g, dtype=torch.bool))

    def objective(self, model: Model, batch: SyntheticBatch) -> Tensor:
        """Per-dataset loss with grad flowing into batch.X / batch.y."""
        return self.loss_fn(model.forward_train(batch), batch)
