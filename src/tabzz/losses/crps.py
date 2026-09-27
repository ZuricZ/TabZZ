import numpy as np
import torch
from torch import Tensor

from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.interfaces.loss import Loss


def pinball(q: Tensor, y: Tensor, tau: Tensor) -> Tensor:
    """Pinball (quantile) loss at each level.

    pinball_τ(q, y) = (y − q)·(τ − 1{y < q}).

    Args:
        q: Predicted quantiles, shape (..., m).
        y: Targets, shape (...).
        tau: Quantile levels, shape (m,).

    Returns:
        Per-level pinball loss, shape (..., m), non-negative.
    """
    diff = y.unsqueeze(-1) - q  # (..., m)
    return diff * (tau - (diff < 0).to(q.dtype))


def crps_from_quantiles(q: Tensor, y: Tensor, tau: Tensor) -> Tensor:
    """CRPS as twice the integral of the pinball loss over τ (trapezoid).

    CRPS = 2 ∫₀¹ pinball_τ dτ  (Laio & Tamea 2007; Gneiting & Ranjan 2011).
    Separable across levels — it does NOT prevent crossing; the monotone head
    does. Near-equivalent to TabICL v2's 999-level pinball objective.

    Args:
        q: Predicted quantiles, shape (..., m).
        y: Targets, shape (...).
        tau: Quantile levels, shape (m,), ascending in (0, 1).

    Returns:
        CRPS per element, shape (...), non-negative.
    """
    return 2.0 * torch.trapz(pinball(q, y, tau), tau, dim=-1)


def crps_scorer(q: np.ndarray, y: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """NumPy mirror of `crps_from_quantiles` for sklearn baselines.

    Args:
        q: Predicted quantiles, shape (..., m).
        y: Targets, shape (...).
        tau: Quantile levels, shape (m,).

    Returns:
        CRPS per element, shape (...).
    """
    return crps_from_quantiles(
        torch.as_tensor(q, dtype=torch.float32),
        torch.as_tensor(y, dtype=torch.float32),
        torch.as_tensor(tau, dtype=torch.float32),
    ).numpy()


def crps_ensemble(samples: Tensor, y: Tensor) -> Tensor:
    """Fair (unbiased) CRPS of an M-member ensemble, elementwise.

    CRPS_M(y) = mean_j |X_j - y| - 1/(2M(M-1)) sum_{j!=k} |X_j - X_k|. The pairwise
    term is computed in O(M log M) from the sorted members:
    sum_{j,k} |X_j - X_k| = 2 sum_i (2i - M - 1) X_(i), with i 1-based.

    Args:
        samples: (..., M) ensemble members.
        y: (...) realized targets.

    Returns:
        (...) per-element CRPS.

    Raises:
        ValueError: If M < 2.
    """
    m = samples.shape[-1]
    if m < 2:
        raise ValueError(f"the fair ensemble CRPS needs at least 2 members, got {m}")
    xs = samples.sort(dim=-1).values
    i = torch.arange(1, m + 1, dtype=samples.dtype, device=samples.device)
    spread = ((2 * i - m - 1) * xs).sum(dim=-1) / (m * (m - 1))
    return (samples - y.unsqueeze(-1)).abs().mean(dim=-1) - spread


class CRPSLoss(Loss):
    """Per-dataset mean CRPS over test rows (unreduced).

    Consumes the monotone head's quantiles `(B, M, m)` and continuous test
    targets from `batch.y`. Returns mean CRPS per dataset, shape (B,). The
    un-ridged form (eta=0) is both the training loss and the tilt reward.

    Args:
        num_quantiles: Number of quantile levels (must match the head).
        eta: Cramér midpoint-ridge weight (paper Appendix, "A Robust Variant of
            the Loss"). Only eta=0 is implemented.

    Raises:
        NotImplementedError: If eta > 0 (robust ridge variant not implemented).
    """

    is_strictly_proper = True

    def __init__(self, num_quantiles: int = 999, eta: float = 0.0) -> None:
        if eta != 0.0:
            raise NotImplementedError(
                "Cramér midpoint-ridge (eta>0) not implemented; run with eta=0."
            )
        self.eta = eta
        self.tau = torch.linspace(0.0, 1.0, num_quantiles + 2)[1:-1]  # (m,)

    def __call__(self, prediction: Tensor, batch: SyntheticBatch) -> Tensor:
        """Compute per-dataset mean CRPS over test rows.

        Args:
            prediction: Monotone quantiles, shape (B, test_size, num_quantiles).
            batch: SyntheticBatch with continuous test targets in `y`.

        Returns:
            Per-dataset mean CRPS, shape (B,). No reduction across datasets.
        """
        B, test_size, _ = prediction.shape
        train_size = int(batch.train_sizes.min().item())
        y_test = batch.y[:, train_size : train_size + test_size].to(prediction.device)
        tau = self.tau.to(prediction.device)
        per_row = crps_from_quantiles(prediction, y_test, tau)  # (B, test_size)
        return per_row.mean(dim=1)  # (B,)
