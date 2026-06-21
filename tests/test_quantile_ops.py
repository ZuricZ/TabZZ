import torch

from tabzz.losses.quantile_ops import sample_from_quantiles, energy_crps


def _tau(m: int) -> torch.Tensor:
    return torch.linspace(0.0, 1.0, m + 2)[1:-1]


def test_sample_from_uniform_quantiles_recovers_u():
    # If the quantile function is the identity (q_j = tau_j), the distribution is
    # Uniform(0,1) and inverse-CDF sampling at u returns ~u.
    m = 99
    tau = _tau(m)
    q = tau.clone().expand(4, m)          # (B=4, m)
    u = torch.rand(4, 50)
    s = sample_from_quantiles(q, tau, u)
    assert s.shape == (4, 50)
    assert torch.allclose(s, u, atol=1e-2)


def test_sample_is_monotonic_in_u():
    m = 51
    tau = _tau(m)
    q = torch.cumsum(torch.rand(1, m).abs() + 0.1, dim=-1).expand(2, m)  # increasing
    u = torch.linspace(0.05, 0.95, 20).expand(2, 20)
    s = sample_from_quantiles(q, tau, u)
    assert (s[:, 1:] - s[:, :-1] >= -1e-5).all()


def test_energy_crps_zero_when_samples_equal_target():
    target = torch.tensor([1.5, -2.0])
    samples = target.unsqueeze(-1).expand(2, 16).clone()
    crps = energy_crps(samples, target)
    assert crps.shape == (2,)
    assert torch.allclose(crps, torch.zeros(2), atol=1e-6)


def test_energy_crps_matches_point_prediction_abs_error():
    # A point predictor (all samples equal c) has CRPS = |c - y|.
    target = torch.tensor([0.0, 3.0])
    c = torch.tensor([1.0, 1.0])
    samples = c.unsqueeze(-1).expand(2, 8).clone()
    crps = energy_crps(samples, target)
    assert torch.allclose(crps, (c - target).abs(), atol=1e-6)
