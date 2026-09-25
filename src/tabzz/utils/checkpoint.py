import os
import random
from pathlib import Path

import numpy as np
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
    tmp = f"{path}.tmp"
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": loss,
        },
        tmp,
    )
    os.replace(tmp, path)  # atomic: an existing file at `path` is always complete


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


def save_training_state(
    path: str | Path, scheme, generator: torch.Generator, extra: dict | None = None
) -> None:
    """Write a resumable mid-run checkpoint, atomically.

    Saves the scheme state (model, optimizer, scheduler, adversary, reward,
    anchor, step), the data-stream generator and every global RNG. Written to a
    temp file and renamed, so a preemption mid-write leaves the previous
    checkpoint intact.

    Args:
        path: Destination file.
        scheme: A TrainingScheme at a refresh boundary.
        generator: The data-stream generator passed to ``scheme.step``.
        extra: Caller state to store alongside (e.g. early-stopping state).

    Raises:
        RuntimeError: If the scheme is mid refresh window.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "scheme": scheme.state_dict(),
        "generator": generator.get_state(),
        "extra": extra,
        "rng": {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy": np.random.get_state(),
            "random": random.getstate(),
        },
    }
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_training_state(path: str | Path, scheme, generator: torch.Generator) -> dict:
    """Restore a checkpoint written by :func:`save_training_state`.

    Args:
        path: Checkpoint file.
        scheme: A freshly built TrainingScheme with the same config.
        generator: The data-stream generator; its state is overwritten.

    Returns:
        Dict with ``"step"`` (steps already taken) and ``"extra"`` (caller state or None).
    """
    # weights_only=False: the numpy RNG state is not a tensor. These files are our own.
    state = torch.load(path, map_location="cpu", weights_only=False)
    scheme.load_state_dict(state["scheme"])
    generator.set_state(state["generator"])
    rng = state["rng"]
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])
    np.random.set_state(rng["numpy"])
    random.setstate(rng["random"])
    return {"step": int(state["scheme"]["step"]), "extra": state.get("extra")}
