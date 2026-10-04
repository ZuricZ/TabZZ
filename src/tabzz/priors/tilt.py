import torch
from torch import Tensor


def snis_weights(excess_losses: Tensor, beta: float) -> Tensor:
    """Self-normalized importance sampling weights (paper, "Importance Sampling").

    w_i = exp(beta * g_i) / sum_j exp(beta * g_j)

    This is a softmax over excess losses — trivial to implement, free of Z.
    beta=0 gives uniform weights (recovers plain training on the prior).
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
    """SNIS-weighted scalar training objective (paper, "The Assembled Objective").

    L_tilde(theta) = sum_i w_i * l_theta(D_i)

    Gradients flow through per_dataset_losses only; weights are stop-gradiented
    (treating w_i as constants — exact by Danskin's theorem and, in rounds, by
    the frozen reward).

    Args:
        per_dataset_losses: (B,) l_theta(D_i), with gradient.
        excess_losses:       (B,) g_theta(D_i) = l_theta - l_star. No gradient.
        beta: inverse temperature.

    Returns:
        Scalar weighted objective.
    """
    weights = snis_weights(excess_losses, beta)  # (B,), no grad
    return (weights * per_dataset_losses).sum()


def beta_from_kl_budget(excess_losses: Tensor, target_kl: float) -> float:
    """Find beta such that KL(p_tilde^beta || p_phi) = target_kl (paper, Prop. "tilt").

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


def ess_fraction(weights: Tensor) -> float:
    """Effective-sample-size fraction ESS / B for normalized weights.

    Args:
        weights: (B,) non-negative weights (any positive scale).

    Returns:
        (1 / Σ wᵢ²) / B, in (0, 1].
    """
    w = weights.detach().float()
    w = w / w.sum()
    return float(1.0 / (w**2).sum().item()) / w.numel()


def solve_beta_for_ess(
    g: Tensor,
    target_frac: float,
    beta_min: float = 0.0,
    beta_max: float = 1e4,
    n_iter: int = 60,
) -> float:
    """Find β such that ESS(β) / B ≈ target_frac.

    The upper bracket doubles from 1 until ESS drops below the target (or
    beta_max is hit), then bisects. The old fixed cap of 20 could not reach the
    target when g is in CRPS units (~0.03) — audit F4. If the target is still
    not reached at beta_max, beta_max is returned; callers log that as saturation.

    Args:
        g: Per-dataset rewards (B,), no gradient required.
        target_frac: Target ESS / B in (0, 1).
        beta_min: Lower bound. Defaults to 0.0 (uniform weights).
        beta_max: Upper bound for the doubling bracket. Defaults to 1e4.
        n_iter: Bisection iterations. Defaults to 60.

    Returns:
        β (float). 0.0 when g is constant or B < 2.
    """
    g = g.detach().float()
    B = g.shape[0]
    if B < 2 or float(g.max() - g.min()) < 1e-12:
        return float(beta_min)
    target_ess = target_frac * B

    def ess(beta: float) -> float:
        log_w = beta * g
        w = (log_w - log_w.max()).exp()
        return float((w.sum() ** 2) / (w**2).sum())

    hi = max(beta_min, 1.0)
    while ess(hi) > target_ess and hi < beta_max:
        hi = min(hi * 2.0, beta_max)
    lo = beta_min
    for _ in range(n_iter):
        mid = (lo + hi) / 2.0
        if ess(mid) > target_ess:
            lo = mid
        else:
            hi = mid
    return float((lo + hi) / 2.0)
