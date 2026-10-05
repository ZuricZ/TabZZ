"""Degenerate-dataset detection (audit F7, layer 1: the prior rejects and resamples)."""

import torch
from torch import Tensor


def is_degenerate(X: Tensor, y: Tensor, train_size: int, min_std: float, task: str) -> bool:
    """True if the dataset is non-finite or (regression) has a near-constant train target.

    For regression, std is measured on standardized targets (after Reg2Cls and
    restandardize_by_train), so catches exact or near-constant targets; raw scale
    is not observable.

    Args:
        X: (T, H) features.
        y: (T,) targets.
        train_size: Context rows.
        min_std: Minimum train-target std for regression.
        task: "regression" or "classification".

    Returns:
        Whether the dataset must be rejected.
    """
    X = X.detach()
    y = y.detach()
    if not (torch.isfinite(X).all() and torch.isfinite(y.float()).all()):
        return True
    if task == "regression" and train_size > 1:
        return float(y[:train_size].float().std()) < min_std
    return False
