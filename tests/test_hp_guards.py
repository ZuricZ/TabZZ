import pytest
import torch
import torch.nn as nn

from tabzz.priors.hp_guards import CLAMP_BOUNDS, clamp_phi, entropy_floor, kl_from_init


def _make_phi():
    """Minimal phi with one continuous and one discrete HP."""
    return nn.ParameterDict(
        {
            "init_std_log_mean": nn.Parameter(torch.tensor(0.0)),
            "init_std_log_std": nn.Parameter(torch.tensor(-1.0)),
            "is_causal_logits": nn.Parameter(torch.zeros(2)),
        }
    )


def test_kl_from_init_zero_at_init():
    phi = _make_phi()
    phi_0 = {k: v.detach().clone() for k, v in phi.items()}
    kl = kl_from_init(phi, phi_0)
    assert kl.item() == pytest.approx(0.0, abs=1e-5)


def test_kl_from_init_positive_after_perturbation():
    phi = _make_phi()
    phi_0 = {k: v.detach().clone() for k, v in phi.items()}
    with torch.no_grad():
        phi["init_std_log_mean"].fill_(2.0)
    kl = kl_from_init(phi, phi_0)
    assert kl.item() > 0.0


def test_kl_has_grad():
    phi = _make_phi()
    phi_0 = {k: v.detach().clone() for k, v in phi.items()}
    kl = kl_from_init(phi, phi_0)
    kl.backward()
    assert phi["init_std_log_mean"].grad is not None


def test_entropy_floor_zero_when_above_threshold():
    phi = nn.ParameterDict({"x_logits": nn.Parameter(torch.zeros(4))})  # uniform → H=log(4)≈1.39
    penalty = entropy_floor(phi, min_entropy=0.3)
    assert penalty.item() == pytest.approx(0.0, abs=1e-5)


def test_entropy_floor_positive_when_collapsed():
    phi = nn.ParameterDict({"x_logits": nn.Parameter(torch.tensor([100.0, -100.0]))})
    penalty = entropy_floor(phi, min_entropy=0.3)
    assert penalty.item() > 0.0


def test_kl_beta_nonnegative_after_perturbation():
    phi = nn.ParameterDict(
        {
            "mlp_dropout_prob_log_b": nn.Parameter(torch.tensor(0.0)),
            "mlp_dropout_prob_log_k": nn.Parameter(torch.tensor(0.0)),
        }
    )
    phi_0 = {k: v.detach().clone() for k, v in phi.items()}
    with torch.no_grad():
        phi["mlp_dropout_prob_log_b"].fill_(1.5)  # b drifted from 1.0 to ~4.5
    kl = kl_from_init(phi, phi_0)
    assert kl.item() >= 0.0, f"Beta KL should be non-negative, got {kl.item()}"
    assert kl.item() > 0.0


def test_kl_always_nonnegative():
    """All individual KL terms must be non-negative regardless of phi values."""
    torch.manual_seed(0)
    for _ in range(20):
        phi = nn.ParameterDict(
            {
                "init_std_log_mean": nn.Parameter(torch.randn(1).squeeze()),
                "init_std_log_std": nn.Parameter(torch.randn(1).squeeze()),
                "mlp_dropout_prob_log_b": nn.Parameter(torch.rand(1).squeeze() * 2),
                "mlp_dropout_prob_log_k": nn.Parameter(torch.rand(1).squeeze() * 2),
                "is_causal_logits": nn.Parameter(torch.randn(2)),
            }
        )
        phi_0 = {k: v.detach().clone() for k, v in phi.items()}
        with torch.no_grad():
            for p in phi.values():
                p.add_(torch.randn_like(p) * 0.5)
        kl = kl_from_init(phi, phi_0)
        assert kl.item() >= -1e-5, f"KL should be non-negative, got {kl.item()}"


def test_clamp_phi_keeps_within_bounds():
    phi = nn.ParameterDict(
        {
            "init_std_log_mean": nn.Parameter(torch.tensor(100.0)),  # way above max
            "noise_std_log_mean": nn.Parameter(torch.tensor(-100.0)),  # way below min
        }
    )
    clamp_phi(phi)
    lo, hi = CLAMP_BOUNDS["init_std_log_mean"]
    assert phi["init_std_log_mean"].item() <= hi + 1e-6
    lo2, hi2 = CLAMP_BOUNDS["noise_std_log_mean"]
    assert phi["noise_std_log_mean"].item() >= lo2 - 1e-6
