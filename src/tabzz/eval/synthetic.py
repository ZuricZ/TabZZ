from __future__ import annotations

import torch

from tabzz.interfaces.model import Model
from tabzz.interfaces.prior import Prior
from tabzz.interfaces.loss import Loss


@torch.no_grad()
def eval_synthetic(
    model: Model,
    prior: Prior,
    loss_fn: Loss,
    num_batches: int = 10,
    batch_size: int | None = None,
    generator: torch.Generator | None = None,
) -> float:
    """Compute mean per-dataset NLL over held-out synthetic batches.

    Args:
        model: The model implementing the Model interface.
        prior: A Prior used to sample synthetic datasets.
        loss_fn: A Loss callable returning unreduced (B,) losses.
        num_batches: Number of batches to average over.
        batch_size: Number of datasets per batch. Defaults to 8.
        generator: Optional seeded Generator for reproducibility.

    Returns:
        Mean per-dataset NLL as a Python float.
    """
    model.eval()
    if generator is None:
        generator = torch.Generator()
        generator.manual_seed(2**31 - 1)

    total, count = 0.0, 0
    bs = batch_size or 8
    for _ in range(num_batches):
        batch = prior.sample(bs, generator=generator)
        logits = model.forward_train(batch)
        losses = loss_fn(logits, batch)
        total += losses.sum().item()
        count += losses.shape[0]
    model.train()
    return total / count
