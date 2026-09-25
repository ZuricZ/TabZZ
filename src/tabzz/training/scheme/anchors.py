"""Anti-forgetting anchors toward a reference model θ₀ (audit F3).

L2SP follows Real-TabPFN (penalize ‖θ − θ₀‖²). DistillAnchor penalizes the
squared 2-Wasserstein distance between the model's and θ₀'s predictive
quantile functions — a cheap, differentiable stand-in for the paper's Cramér
distance with the same minimizer (identical predictive distributions).
"""

import copy
from abc import ABC, abstractmethod

import torch
from torch import Tensor

from tabzz.interfaces.dataset import SyntheticBatch


class Anchor(ABC):
    """Penalty pulling the model toward a snapshot θ₀."""

    @abstractmethod
    def penalty(self, model, batch: SyntheticBatch) -> Tensor:
        """Scalar penalty with grad w.r.t. the model's trainable params.

        Args:
            model: The ICL model being trained.
            batch: The (detached) training batch.

        Returns:
            Scalar tensor.
        """

    @abstractmethod
    def refresh(self, model) -> None:
        """Re-snapshot θ₀ from the current model.

        Args:
            model: The ICL model.
        """

    @abstractmethod
    def state_dict(self) -> dict:
        """The θ₀ snapshot, for mid-run checkpoints (it moves under anchor_refresh_every)."""

    @abstractmethod
    def load_state_dict(self, state: dict) -> None:
        """Restore the θ₀ snapshot saved by :meth:`state_dict`.

        Args:
            state: Output of :meth:`state_dict`.
        """


class L2SPAnchor(Anchor):
    """γ·Σ‖θ − θ₀‖² over trainable parameters.

    Args:
        model: The ICL model (snapshot taken now).
        gamma: Penalty weight.
    """

    def __init__(self, model, gamma: float) -> None:
        self.gamma = gamma
        self.refresh(model)

    def refresh(self, model) -> None:
        """Snapshot the trainable parameters."""
        self.ref = [p.detach().clone() for p in model.trainable_parameters()]

    def state_dict(self) -> dict:
        """The snapshot tensors."""
        return {"ref": [r.detach().cpu().clone() for r in self.ref]}

    def load_state_dict(self, state: dict) -> None:
        """Copy the saved snapshot into the current (device-placed) reference."""
        with torch.no_grad():
            for r, v in zip(self.ref, state["ref"], strict=True):
                r.copy_(v)

    def penalty(self, model, batch: SyntheticBatch) -> Tensor:
        """γ·Σ‖θ − θ₀‖²."""
        params = list(model.trainable_parameters())
        total = sum(((p - r) ** 2).sum() for p, r in zip(params, self.ref, strict=True))
        return self.gamma * total


class DistillAnchor(Anchor):
    """γ·mean over datasets/rows/τ of (q_θ − q_θ₀)² on the training batch.

    Args:
        model: The ICL model (a frozen deep copy is taken now).
        gamma: Penalty weight.
    """

    def __init__(self, model, gamma: float) -> None:
        self.gamma = gamma
        self.refresh(model)

    def refresh(self, model) -> None:
        """Deep-copy the module as the frozen reference."""
        ref = copy.copy(model)
        ref.module = copy.deepcopy(model.module)
        for p in ref.module.parameters():
            p.requires_grad = False
        self.ref = ref

    def state_dict(self) -> dict:
        """The reference module's weights."""
        weights = self.ref.module.state_dict()
        return {"ref": {k: v.detach().cpu().clone() for k, v in weights.items()}}

    def load_state_dict(self, state: dict) -> None:
        """Load the saved weights into the reference module."""
        self.ref.module.load_state_dict(state["ref"])

    def penalty(self, model, batch: SyntheticBatch) -> Tensor:
        """γ·mean((q_θ − q₀)²)."""
        with torch.no_grad():
            q0 = self.ref.forward_train(batch)
        q = model.forward_train(batch)
        return self.gamma * ((q - q0) ** 2).mean()
