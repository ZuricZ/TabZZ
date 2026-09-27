"""Fair (unbiased) ensemble CRPS: the oracle reference's estimator."""

import math

import pytest
import torch
from torch.distributions import Normal

from tabzz.losses.crps import crps_ensemble, crps_from_quantiles

_N = Normal(0.0, 1.0)


def _gauss_crps(y: torch.Tensor) -> torch.Tensor:
    return y * (2 * _N.cdf(y) - 1) + 2 * torch.exp(_N.log_prob(y)) - 1 / math.sqrt(math.pi)


def test_matches_closed_form_gaussian_for_large_ensembles():
    torch.manual_seed(0)
    y = torch.tensor([-2.0, -0.5, 0.0, 0.3, 1.7])
    got = crps_ensemble(torch.randn(5, 20000), y)
    assert torch.allclose(got, _gauss_crps(y), atol=0.03)


def test_is_unbiased_for_tiny_ensembles():
    # The biased (1/2M²) form is off by ~0.14 at M=4; the fair form is unbiased.
    torch.manual_seed(0)
    y = torch.full((2000,), 0.3)
    got = crps_ensemble(torch.randn(2000, 4), y).mean()
    assert abs(float(got) - float(_gauss_crps(torch.tensor(0.3)))) < 0.03


def test_degenerate_ensemble_is_absolute_error():
    samples = torch.full((3, 8), 2.0)
    y = torch.tensor([2.0, 1.0, 4.5])
    assert torch.allclose(crps_ensemble(samples, y), torch.tensor([0.0, 1.0, 2.5]))


def test_agrees_with_quantile_quadrature():
    torch.manual_seed(0)
    y = torch.tensor([-1.0, 0.2, 2.0])
    tau = torch.linspace(0.0, 1.0, 1001)[1:-1]
    q = _N.icdf(tau).expand(3, -1).unsqueeze(0)
    quad = crps_from_quantiles(q, y.unsqueeze(0), tau)[0]
    assert torch.allclose(crps_ensemble(torch.randn(3, 20000), y), quad, atol=0.03)


def test_rejects_single_member():
    with pytest.raises(ValueError, match="at least 2"):
        crps_ensemble(torch.zeros(4, 1), torch.zeros(4))
