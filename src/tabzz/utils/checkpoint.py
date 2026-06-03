from __future__ import annotations

import torch
import torch.nn as nn


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    path: str,
) -> None:
    """Persist model and optimizer state to disk.

    Args:
        model: The model whose ``state_dict`` will be saved.
        optimizer: The optimizer whose ``state_dict`` will be saved.
        epoch: Training epoch index to record in the checkpoint.
        loss: Most recent loss value to record in the checkpoint.
        path: File-system path where the checkpoint will be written.
    """
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": loss,
        },
        path,
    )


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict:
    """Load a checkpoint from disk and restore model/optimizer state.

    Args:
        path: File-system path of the checkpoint to load.
        model: Model whose parameters will be restored in-place.
        optimizer: Optional optimizer whose state will be restored in-place.

    Returns:
        A dict with keys ``"epoch"`` (int) and ``"loss"`` (float) from the
        saved checkpoint metadata.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return {"epoch": checkpoint["epoch"], "loss": checkpoint["loss"]}
