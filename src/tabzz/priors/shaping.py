from __future__ import annotations

import torch
from torch import Tensor


def reinforce_grad(
    log_probs: Tensor,
    excess_losses: Tensor,
) -> Tensor:
    """REINFORCE (score-function) gradient estimator for prior shaping (Eq. 15).

    grad_phi J(phi) = (1/N) sum_i (g_i - g_bar) * grad_phi log p_phi(D_i)

    The batch-mean excess g_bar acts as a variance-reducing control variate.

    Usage:
        log_probs = prior.log_prob(batch)       # (B,), requires_grad from phi
        excess = tilted_batch.excess            # (B,), no grad
        pseudo_loss = reinforce_grad(log_probs, excess)
        pseudo_loss.sum().backward()            # populates grad_phi

    Returns a pseudo-loss (NOT the true gradient). Its .backward() produces
    the correct REINFORCE gradient in log_probs.grad via autograd.

    Args:
        log_probs: (B,) log p_phi(D_i), attached to prior parameters phi.
        excess_losses: (B,) g_theta(D_i), no gradient.

    Returns:
        (B,) pseudo-loss. Call .sum().backward() on result.
    """
    g = excess_losses.detach()
    advantage = (g - g.mean()).detach()   # (B,) variance-reduced reward; stop-grad
    # Pseudo-loss: gradient w.r.t. log_probs equals advantage (REINFORCE).
    # The constant term (advantage) does not affect the gradient but ensures
    # the returned tensor faithfully reflects the reward signal at log_probs=0.
    return advantage * (log_probs + 1)
