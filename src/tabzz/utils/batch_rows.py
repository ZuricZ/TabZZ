"""Row-level views of a SyntheticBatch (cross-fitting, detaching).

Cross-fitting (audit F8) scores the tilt reward on one half of each dataset's
query rows and trains on the other half, so the tilt weight is independent of
the targets the loss is scored on. TabICL query rows attend only to context
rows, so dropping query rows does not change the predictions for the rest.
"""

from dataclasses import replace

import torch
from torch import Tensor

from tabzz.interfaces.dataset import SyntheticBatch


def detach_batch(batch: SyntheticBatch) -> SyntheticBatch:
    """Return a view of ``batch`` with X, y (and y_oracle) detached from any autograd graph.

    Args:
        batch: A SyntheticBatch, possibly carrying grad to prior parameters.

    Returns:
        The same batch with detached tensors.
    """
    y_oracle = None if batch.y_oracle is None else batch.y_oracle.detach()
    return replace(batch, X=batch.X.detach(), y=batch.y.detach(), y_oracle=y_oracle)


def select_query_rows(batch: SyntheticBatch, idx: Tensor) -> SyntheticBatch:
    """Keep every context row plus the query rows at absolute positions ``idx``.

    Args:
        batch: Source batch; context is the first ``train_sizes.min()`` rows.
        idx: 1-D tensor of absolute row indices, each >= ``train_sizes.min()``.

    Returns:
        A batch with the context rows first, then the selected query rows in
        ascending order; ``train_sizes`` set to the common context size.
    """
    n = int(batch.train_sizes.min().item())
    keep = torch.cat([torch.arange(n), idx.detach().cpu().sort().values]).to(batch.X.device)
    t_new = int(keep.numel())
    return replace(
        batch,
        X=batch.X[:, keep],
        y=batch.y[:, keep],
        seq_lens=torch.full_like(batch.seq_lens, t_new),
        train_sizes=torch.full_like(batch.train_sizes, n),
        y_oracle=None if batch.y_oracle is None else batch.y_oracle[:, keep],
    )


def split_query_rows(
    batch: SyntheticBatch, generator: torch.Generator
) -> tuple[SyntheticBatch, SyntheticBatch]:
    """Split the query rows into disjoint (score, loss) halves over shared context.

    Args:
        batch: Source batch.
        generator: CPU torch RNG for the row permutation.

    Returns:
        ``(score_batch, loss_batch)``. The score half has ``m // 2`` query rows,
        the loss half the remaining ``m - m // 2``.

    Raises:
        ValueError: If the batch has fewer than 2 query rows.
    """
    n = int(batch.train_sizes.min().item())
    m = int(batch.X.shape[1]) - n
    if m < 2:
        raise ValueError(
            f"cross-fitting needs >= 2 query rows, got {m} (T={batch.X.shape[1]}, context={n})"
        )
    perm = torch.randperm(m, generator=generator) + n
    half = m // 2
    return select_query_rows(batch, perm[:half]), select_query_rows(batch, perm[half:])
