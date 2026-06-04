from __future__ import annotations

from torch import Tensor


def reweight_loss(per_dataset_losses: Tensor, weights: Tensor) -> Tensor:
    """IS-weighted aggregation of per-dataset losses (Eq. 11, tab_gan_v2.tex).

    L_tilde(theta) = sum_i w_i * l_theta(D_i)

    Replaces plain .mean() in train_step when using TiltedPrior.
    Gradients flow through per_dataset_losses; weights must be stop-gradiented
    by the caller (snis_weights() always returns detached tensors).

    Args:
        per_dataset_losses: (B,) l_theta(D_i), with gradient.
        weights:            (B,) w_i, no gradient, sums to 1.

    Returns:
        Scalar weighted objective.
    """
    return (weights.to(per_dataset_losses.device) * per_dataset_losses).sum()
