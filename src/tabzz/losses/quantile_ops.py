import torch
from torch import Tensor


def sample_from_quantiles(q: Tensor, tau: Tensor, u: Tensor) -> Tensor:
    """Inverse-CDF sample from a quantile function via linear interpolation.

    Treats `q` as the values of a (non-decreasing) quantile function at levels
    `tau`, and returns its value at each requested level `u` by linear
    interpolation between the bracketing knots. Differentiable w.r.t. `q` (the
    interpolation weights depend only on the constants `u`, `tau`).

    Args:
        q: Quantile values of shape (*batch, m), non-decreasing along the last axis.
        tau: Levels of shape (m,), strictly increasing in (0, 1).
        u: Query levels of shape (*batch, S), values in (0, 1).

    Returns:
        Sampled values of shape (*batch, S).
    """
    m = tau.shape[0]
    uc = u.clamp(min=float(tau[0]), max=float(tau[-1]))
    idx = torch.searchsorted(tau, uc.contiguous(), right=True).clamp(1, m - 1)  # (*batch, S)
    lo = idx - 1
    tau_lo = tau[lo]
    tau_hi = tau[idx]
    q_lo = torch.gather(q, -1, lo)
    q_hi = torch.gather(q, -1, idx)
    w = (uc - tau_lo) / (tau_hi - tau_lo).clamp(min=1e-12)
    return q_lo + w * (q_hi - q_lo)


def energy_crps(samples: Tensor, target: Tensor) -> Tensor:
    """CRPS of an empirical (sample) predictive via the energy estimator.

    CRPS(F, t) ≈ mean_s|z_s − t| − ½·mean_{s,s'}|z_s − z_{s'}| (Gneiting & Raftery
    2007). Strictly proper. Used to score the convolution predictive
    q^y = Q^f ∗ Q^ν, whose samples are drawn in sample space.

    The second term averages over all S² pairs including the s==s' diagonal — the
    standard biased-but-consistent V-statistic (bias O(1/S), vanishing as S→∞, and
    exact at the point-mass limit). Use S(S−1) excluding the diagonal for the
    unbiased U-statistic if needed.

    Args:
        samples: Predictive samples of shape (*batch, S).
        target: Observations of shape (*batch).

    Returns:
        Per-element CRPS of shape (*batch), non-negative up to estimator noise.
    """
    term1 = (samples - target.unsqueeze(-1)).abs().mean(dim=-1)
    diff = (samples.unsqueeze(-1) - samples.unsqueeze(-2)).abs()
    term2 = 0.5 * diff.mean(dim=(-1, -2))
    return term1 - term2
