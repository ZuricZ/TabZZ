"""Regression evaluation metrics for TabZZ."""

import torch
from torch import Tensor

from tabzz.losses.crps import crps_from_quantiles


def crps_metric(q: Tensor, y: Tensor, tau: Tensor) -> Tensor:
    """Mean CRPS over test points.

    Args:
        q: Predicted quantiles, shape (test_size, m).
        y: True targets, shape (test_size,).
        tau: Quantile levels, shape (m,).

    Returns:
        Scalar CRPS (mean over test points).
    """
    return crps_from_quantiles(q, y, tau).mean()


def nll_metric(logits: Tensor, y: Tensor) -> Tensor:
    """Mean NLL (cross-entropy) over test points.

    Args:
        logits: Class log-probabilities, shape (test_size, C).
        y: True class labels, shape (test_size,), dtype long.

    Returns:
        Scalar NLL.
    """
    import torch.nn.functional as F

    return F.cross_entropy(logits, y)


def rmse_metric(pred: Tensor, y: Tensor) -> Tensor:
    """Root mean squared error.

    Args:
        pred: Predictions, shape (test_size,).
        y: Targets, shape (test_size,).

    Returns:
        Scalar RMSE.
    """
    return (pred - y).pow(2).mean().sqrt()


def crossing_rate(q: Tensor) -> Tensor:
    """Fraction of adjacent quantile pairs that cross (q[i+1] < q[i]).

    Args:
        q: Predicted quantiles, shape (..., m), where m is the number of levels.

    Returns:
        Scalar fraction in [0, 1]. 0.0 means structurally non-crossing.
    """
    return (q[..., 1:] < q[..., :-1]).float().mean()


def pit_histogram(q: Tensor, y: Tensor, tau: Tensor, n_bins: int = 10) -> Tensor:
    """Probability Integral Transform histogram (calibration check).

    For a well-calibrated forecast, the PIT values u_i = F̂(y_i) are uniform
    on [0,1]. Returns a normalised histogram (sums to 1) of PIT values.

    Args:
        q: Predicted quantiles, shape (test_size, m).
        y: True targets, shape (test_size,).
        tau: Quantile levels, shape (m,), ascending in (0, 1).
        n_bins: Number of histogram bins. Defaults to 10.

    Returns:
        Normalised histogram of shape (n_bins,).
    """
    # PIT value for each test point: fraction of quantile levels below y
    pit = (q < y.unsqueeze(-1)).float().mean(dim=-1)  # (test_size,)
    counts = torch.zeros(n_bins)
    edges = torch.linspace(0.0, 1.0, n_bins + 1)
    for i in range(n_bins):
        lo, hi = edges[i].item(), edges[i + 1].item()
        mask = (pit >= lo) & (pit < hi) if i < n_bins - 1 else (pit >= lo) & (pit <= hi)
        counts[i] = mask.float().sum()
    return counts / counts.sum().clamp(min=1.0)
