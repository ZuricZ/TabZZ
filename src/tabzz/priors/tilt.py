from __future__ import annotations
import torch
from torch import Tensor


def snis_weights(excess_losses: Tensor, beta: float) -> Tensor:
    """Self-normalized importance sampling weights (Eq. 11, tab_gan_v2.tex).

    w_i = exp(beta * g_i) / sum_j exp(beta * g_j)

    This is a softmax over excess losses — trivial to implement, free of Z.
    beta=0 gives uniform weights (recovers plain training, Eq. 2).
    Large beta concentrates mass on the highest-excess-loss dataset.

    Args:
        excess_losses: (B,) g_theta(D_i) = l_theta(D_i) - l_star(D_i). No gradient.
        beta: inverse temperature >= 0. Dual to KL budget epsilon.

    Returns:
        (B,) non-negative weights summing to 1, no gradient.
    """
    scaled = beta * excess_losses.detach()
    return torch.softmax(scaled, dim=0)


def tilted_objective(
    per_dataset_losses: Tensor,
    excess_losses: Tensor,
    beta: float,
) -> Tensor:
    """SNIS-weighted scalar training objective (Eq. 11, tab_gan_v2.tex).

    L_tilde(theta) = sum_i w_i * l_theta(D_i)

    Gradients flow through per_dataset_losses only; weights are stop-gradiented
    (treating w_i as constants per Sec. 4 of tab_gan_v2.tex).

    Args:
        per_dataset_losses: (B,) l_theta(D_i), with gradient.
        excess_losses:       (B,) g_theta(D_i) = l_theta - l_star. No gradient.
        beta: inverse temperature.

    Returns:
        Scalar weighted objective.
    """
    weights = snis_weights(excess_losses, beta)   # (B,), no grad
    return (weights * per_dataset_losses).sum()


def beta_from_kl_budget(excess_losses: Tensor, target_kl: float) -> float:
    """Find beta such that KL(p_tilde^beta || p_phi) = target_kl (Eq. 8).

    KL(p_tilde^beta || p_phi) = beta * E_{p_tilde^beta}[g] - log Z(beta)
    Strictly increasing in beta from 0 (at beta=0) to infinity.
    Solved by bisection over beta in [0, 100].

    Args:
        excess_losses: (B,) sample of g_theta(D_i) from p_phi.
        target_kl:     epsilon — desired KL budget.

    Returns:
        beta >= 0 (float).
    """
    if target_kl <= 0:
        return 0.0

    g = excess_losses.detach().float()
    N = float(len(g))

    def kl_at(beta: float) -> float:
        log_Z = torch.logsumexp(beta * g, dim=0) - torch.log(torch.tensor(N))
        weights = torch.softmax(beta * g, dim=0)
        return float(beta * (weights * g).sum() - log_Z)

    lo, hi = 0.0, 100.0
    for _ in range(64):
        mid = (lo + hi) / 2
        if kl_at(mid) < target_kl:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2
