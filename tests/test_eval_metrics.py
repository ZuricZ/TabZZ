import torch

from tabzz.eval.metrics import crossing_rate, crps_metric, pit_histogram, rmse_metric


def test_crps_metric_shape():
    m = 99
    tau = torch.linspace(0, 1, m + 2)[1:-1]
    q = torch.cumsum(torch.rand(16, m) + 0.05, dim=-1)
    y = torch.randn(16)
    out = crps_metric(q, y, tau)
    assert out.shape == ()  # scalar


def test_crps_metric_nonneg():
    m = 99
    tau = torch.linspace(0, 1, m + 2)[1:-1]
    q = torch.cumsum(torch.rand(8, m) + 0.05, dim=-1)
    y = torch.randn(8)
    assert crps_metric(q, y, tau) >= 0


def test_rmse_metric():
    pred = torch.tensor([1.0, 2.0, 3.0])
    y = torch.tensor([1.0, 2.0, 3.0])
    assert rmse_metric(pred, y).item() < 1e-6


def test_crossing_rate_monotone():
    q = torch.cumsum(torch.rand(4, 5, 99) + 0.1, dim=-1)
    assert crossing_rate(q).item() == 0.0


def test_crossing_rate_random():
    q = torch.randn(4, 5, 99)
    assert crossing_rate(q).item() > 0.0


def test_pit_histogram_shape():
    m = 99
    tau = torch.linspace(0, 1, m + 2)[1:-1]
    q = torch.cumsum(torch.rand(100, m) + 0.05, dim=-1)
    y = torch.randn(100)
    hist = pit_histogram(q, y, tau, n_bins=10)
    assert hist.shape == (10,)
    assert abs(hist.sum().item() - 1.0) < 1e-5


def test_pit_histogram_uniform_for_perfect_forecast():
    """Perfect calibration => PIT ≈ uniform.

    Construction: q is fixed N(0,1) quantiles for all points; y ~ N(0,1).
    Then PIT(y_i) = Phi(y_i) which is uniform on [0,1].
    """
    torch.manual_seed(0)
    m = 999
    tau = torch.linspace(0, 1, m + 2)[1:-1]
    n = 2000
    y = torch.randn(n)
    # Fixed N(0,1) quantile forecast — correct model for y ~ N(0,1)
    from scipy.stats import norm

    q = torch.tensor(norm.ppf(tau.numpy()), dtype=torch.float32).unsqueeze(0).expand(n, -1)
    hist = pit_histogram(q, y, tau, n_bins=10)
    # Each bin should be ~0.1; allow 0.03 tolerance
    assert (hist - 0.1).abs().max().item() < 0.03
