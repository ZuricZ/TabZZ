"""Finite-difference verification of ∇_φ E[CRPS] via reparam path (P4)."""

import random

import torch

from tabzz.losses.crps import crps_from_quantiles
from tabzz.priors.differentiable_scm import DifferentiableMLPSCM


def _seed_all(seed: int) -> None:
    """Seed both PyTorch and Python's random module.

    Args:
        seed: Integer seed to apply to both RNG states.
    """
    torch.manual_seed(seed)
    random.seed(seed)


def _make_scm(
    std_val: float, requires_grad: bool = False
) -> tuple[DifferentiableMLPSCM, torch.Tensor]:
    """Construct a DifferentiableMLPSCM with deterministic eps_W and mask_W buffers.

    Caller MUST call _seed_all(0) immediately before invoking this function so
    that both torch and Python's random module are reset. This ensures the
    block_wise_dropout mask (which uses random.randint) is identical across calls.

    Args:
        std_val: Value for init_std_tensor.
        requires_grad: Whether init_std_tensor should carry grad.

    Returns:
        Tuple of (DifferentiableMLPSCM instance, init_std_tensor).
    """
    phi = torch.tensor(std_val, requires_grad=requires_grad)
    scm = DifferentiableMLPSCM(
        init_std_tensor=phi,
        noise_std_tensor=torch.tensor(0.01),
        seq_len=32,
        num_features=4,
        num_layers=2,
        hidden_dim=8,
        device="cpu",
    )
    return scm, phi


def test_reparam_fd_check_init_std():
    """Finite-difference gradient of E[CRPS] w.r.t. init_std matches autograd.

    For a scalar knob phi = init_std, verifies:
        (E[CRPS(phi + eps)] - E[CRPS(phi - eps)]) / (2*eps)  ≈  autograd ∇_phi E[CRPS]

    Seeding strategy:
    - _seed_all(0) before each DifferentiableMLPSCM construction fixes both the
      torch eps_W buffers (torch.randn_like) and the Python block_wise_dropout
      mask (random.randint). All three SCMs (phi+eps, phi-eps, autograd) therefore
      share identical frozen buffers.
    - _seed_all(42) before each scm() call fixes the per-forward noise
      (randn_like inside the forward method). All three evaluations see the same
      noise draw, so the function being differentiated is truly identical.
    """
    eps_fd = 0.01
    m = 99
    tau = torch.linspace(0, 1, m + 2)[1:-1]

    # Fix targets independently of the seeding loop.
    _seed_all(99)
    y_test_fixed = torch.randn(16)

    def crps_val(std_val: float) -> float:
        """Evaluate sum(CRPS) at a given std_val with fixed randomness.

        Args:
            std_val: Scalar value for init_std.

        Returns:
            Scalar float: sum of CRPS over 16 test rows.
        """
        _seed_all(0)
        scm, _ = _make_scm(std_val, requires_grad=False)
        _seed_all(42)  # fixes per-forward noise (randn_like calls in forward)
        X, _ = scm()
        q = X[:16, 0].unsqueeze(-1).expand(-1, m)
        return crps_from_quantiles(q, y_test_fixed, tau).sum().item()

    fd_grad = (crps_val(1.0 + eps_fd) - crps_val(1.0 - eps_fd)) / (2 * eps_fd)

    # Autograd gradient — same fixed seeds.
    _seed_all(0)
    scm_ag, phi_ag = _make_scm(1.0, requires_grad=True)
    _seed_all(42)
    X_ag, _ = scm_ag()
    q_ag = X_ag[:16, 0].unsqueeze(-1).expand(-1, m)
    crps_from_quantiles(q_ag, y_test_fixed, tau).sum().backward()

    ag_grad = phi_ag.grad.item()

    rel_err = abs(fd_grad - ag_grad) / (abs(ag_grad) + 1e-8)
    assert rel_err < 0.05, (
        f"FD grad {fd_grad:.6f} != autograd {ag_grad:.6f} (rel err {rel_err:.4f} > 5%)"
    )
