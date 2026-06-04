from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from tabzz.interfaces.model import Model
from tabzz.interfaces.loss import Loss
from tabzz.interfaces.dataset import SyntheticBatch


@dataclass
class TrainState:
    """Mutable training state passed through each train step.

    Attributes:
        step: Current global training step (0-indexed).
    """

    step: int = 0


def train_step(
    model: Model,
    batch: SyntheticBatch,
    loss_fn: Loss,
    optimizer: torch.optim.Optimizer,
    state: TrainState,
    grad_clip: float = 1.0,
    scaler: torch.amp.GradScaler | None = None,
) -> float:
    """Perform one gradient update and return mean loss for logging.

    loss_fn returns unreduced (B,) per-dataset losses; this function
    mean-reduces them. Direction 1 will replace this mean with
    IS-weighted reduction via reweight_loss().

    Args:
        model: The model implementing the Model interface.
        batch: A SyntheticBatch sampled from a Prior.
        loss_fn: A Loss callable returning unreduced (B,) losses.
        optimizer: The optimizer to step.
        state: Mutable TrainState holding the current step counter.
        grad_clip: Max gradient norm for clipping.
        scaler: Optional GradScaler for mixed-precision training.

    Returns:
        The mean loss as a Python float, suitable for logging.
    """
    model.train()
    optimizer.zero_grad(set_to_none=True)
    device_str = next(iter(model.parameters())).device.type

    with torch.amp.autocast(device_str, enabled=scaler is not None):
        logits = model.forward_train(batch)        # (B, test_size, C)
        per_dataset_loss = loss_fn(logits, batch)  # (B,)
        loss = per_dataset_loss.mean()

    if scaler is not None:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

    return loss.item()
