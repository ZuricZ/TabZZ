import math

import torch
import torch.nn as nn
from torch import Tensor

CLAMP_BOUNDS: dict[str, tuple[float, float]] = {
    "init_std_log_mean": (math.log(0.01), math.log(10.0)),
    "noise_std_log_mean": (math.log(0.0001), math.log(0.3)),
    "num_layers_log_mean": (math.log(2.0), math.log(12.0)),
    "num_causes_log_mean": (math.log(1.0), math.log(20.0)),
    "hidden_dim_log_mean": (math.log(4.0), math.log(256.0)),
    "init_std_log_std": (-4.0, math.log(2.0)),
    "noise_std_log_std": (-4.0, math.log(2.0)),
    "num_layers_log_std": (-4.0, math.log(2.0)),
    "num_causes_log_std": (-4.0, math.log(2.0)),
    "hidden_dim_log_std": (-4.0, math.log(2.0)),
    "mlp_dropout_prob_log_b": (-2.0, 4.0),
    "mlp_dropout_prob_log_k": (-2.0, 4.0),
}


def kl_from_init(phi: nn.ParameterDict, phi_0: dict[str, Tensor]) -> Tensor:
    """KL(current phi distributions || initial phi_0 distributions), summed over all HPs.

    Args:
        phi: Current learnable HP meta-distribution parameters.
        phi_0: Frozen snapshot of phi at initialisation time.

    Returns:
        Scalar KL penalty with grad w.r.t. phi.
    """
    total = torch.zeros(1, device=next(iter(phi.values())).device)
    processed: set[str] = set()

    # Continuous: Normal in log-space (log_mean / log_std pairs)
    for key in phi:
        if key.endswith("_log_mean") and key not in processed:
            hp_name = key[: -len("_log_mean")]
            std_key = f"{hp_name}_log_std"
            if std_key not in phi:
                continue
            mu = phi[key]
            log_s = phi[std_key]
            mu_0 = phi_0[key]
            log_s_0 = phi_0[std_key]
            s = log_s.exp()
            s_0 = log_s_0.exp()
            kl = log_s_0 - log_s + (s**2 + (mu - mu_0) ** 2) / (2 * s_0**2) - 0.5
            total = total + kl
            processed |= {key, std_key}

    # Beta: log_b / log_k pairs
    for key in phi:
        if key.endswith("_log_b") and key not in processed:
            hp_name = key[: -len("_log_b")]
            k_key = f"{hp_name}_log_k"
            if k_key not in phi:
                continue
            b = phi[key].exp()
            k = phi[k_key].exp()
            b_0 = phi_0[key].exp()
            k_0 = phi_0[k_key].exp()
            # KL(Beta(b,k) || Beta(b_0,k_0)) = log B(b_0,k_0) - log B(b,k) + ...
            # log B(a,c) = lgamma(a) + lgamma(c) - lgamma(a+c)
            kl = (
                torch.lgamma(b_0)
                + torch.lgamma(k_0)
                - torch.lgamma(b_0 + k_0)
                - torch.lgamma(b)
                - torch.lgamma(k)
                + torch.lgamma(b + k)
                + (b - b_0) * torch.digamma(b)
                + (k - k_0) * torch.digamma(k)
                + (b_0 + k_0 - b - k) * torch.digamma(b + k)
            )
            total = total + kl
            processed |= {key, k_key}

    # Discrete: Categorical logits
    for key in phi:
        if key.endswith("_logits") and key not in processed:
            logits = phi[key]
            logits_0 = phi_0[key]
            p = logits.softmax(dim=-1)
            p_0 = logits_0.softmax(dim=-1)
            kl = (p * (p.log() - p_0.log().detach())).sum()
            total = total + kl
            processed.add(key)

    return total.squeeze()


def entropy_floor(phi: nn.ParameterDict, min_entropy: float) -> Tensor:
    """Penalty for discrete HP distributions whose entropy falls below min_entropy.

    Args:
        phi: Current learnable HP meta-distribution parameters.
        min_entropy: Minimum entropy in nats (e.g. 0.3).

    Returns:
        Scalar penalty >= 0, with grad w.r.t. phi.
    """
    total = torch.zeros(1, device=next(iter(phi.values())).device)
    for key in phi:
        if key.endswith("_logits"):
            p = phi[key].softmax(dim=-1)
            H = -(p * p.log().clamp(min=-20.0)).sum()
            total = total + torch.relu(torch.tensor(min_entropy, device=p.device) - H)
    return total.squeeze()


def clamp_phi(
    phi: nn.ParameterDict,
    bounds: dict[str, tuple[float, float]] = CLAMP_BOUNDS,
) -> None:
    """Hard-clamp phi parameters in-place to keep sampled HP values in valid ranges.

    Args:
        phi: Current learnable HP meta-distribution parameters (modified in-place).
        bounds: Dict mapping parameter key to (lo, hi) clamp range. Defaults to CLAMP_BOUNDS.
    """
    for key, (lo, hi) in bounds.items():
        if key in phi:
            phi[key].data.clamp_(lo, hi)
