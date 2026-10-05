"""Tests for the running-normalizer tilt and the Pareto-k̂ diagnostic."""

import math

import numpy as np
import pytest
import torch

from tabzz.priors.running_tilt import RunningNormalizer, calibrate_beta, pareto_khat
from tabzz.priors.tilt import ess_fraction


def test_weights_average_one_over_b_at_stationarity():
    g = torch.tensor([0.0, 0.1, 0.2, 0.3])
    beta = 2.0
    log_z = float(torch.logsumexp(beta * g, 0) - math.log(4))
    n = RunningNormalizer(beta, log_z, window=8)
    w = n.weights(g)
    assert w.shape == (4,)
    assert float(w.sum()) == pytest.approx(1.0, rel=1e-5)
    assert float(w[3] / w[0]) == pytest.approx(math.exp(beta * 0.3), rel=1e-5)


def test_ema_tracks_shift_in_reward_level():
    n = RunningNormalizer(beta=1.0, log_z=0.0, window=4)
    for _ in range(100):
        n.weights(torch.full((8,), 2.0))
    assert n.log_z == pytest.approx(2.0, abs=1e-3)


def test_window_one_uses_current_batch_only():
    n = RunningNormalizer(beta=1.0, log_z=-5.0, window=1)
    w = n.weights(torch.tensor([0.0, 1.0]))
    assert float(w.sum()) == pytest.approx(1.0, rel=1e-6)


def test_normalizer_no_overflow_large_beta_g():
    n = RunningNormalizer(beta=500.0, log_z=0.0, window=16)
    w = n.weights(torch.tensor([0.0, 0.5, 1.0]))
    assert torch.isfinite(w).all()
    assert float(w.max()) > 0


def test_cap_limits_weight_and_reports_rate():
    n = RunningNormalizer(beta=10.0, log_z=0.0, window=1000, cap=2.0)
    w = n.weights(torch.tensor([0.0, 0.0, 0.0, 3.0]))
    assert float(w.max()) <= 2.0 / 4 + 1e-7
    assert n.last_cap_frac == pytest.approx(0.25)


def test_heavy_batch_moves_z_by_bounded_factor():
    """A single extreme reward must not blow up log_z by more than a·cap."""
    n = RunningNormalizer(beta=1.0, log_z=0.0, window=64, cap=20.0)
    w = n.weights(torch.tensor([50.0, 0.0, 0.0, 0.0]))
    bound = math.log(1.0 - 1.0 / 64.0 + 20.0 / 64.0)
    assert n.log_z <= bound + 1e-9
    assert float(w.max()) <= 20.0 / 4 + 1e-7


def test_cap_zero_unchanged_semantics():
    """With cap=0 the normalizer update is untouched by truncation."""
    n = RunningNormalizer(beta=1.0, log_z=0.0, window=64, cap=0.0)
    g = torch.tensor([50.0, 0.0, 0.0, 0.0])
    n.weights(g)
    lu = (1.0 * g).double()
    expected = math.log((63.0 / 64.0) * 1.0 + (1.0 / 64.0) * float(torch.exp(lu).mean()))
    assert n.log_z == pytest.approx(expected, rel=1e-6)


def test_khat_window_keeps_raw_values():
    """recent must hold the raw beta*g, not the truncated weight, for k-hat."""
    n = RunningNormalizer(beta=1.0, log_z=0.0, window=64, cap=20.0)
    n.weights(torch.tensor([50.0, 0.0, 0.0, 0.0]))
    assert 50.0 in n.recent


def test_weights_device_matches_cpu_input():
    g = torch.tensor([0.0, 0.1, 0.2])
    n = RunningNormalizer(beta=1.0, log_z=0.0, window=4)
    w = n.weights(g)
    assert w.device == g.device
    assert w.dtype == torch.float32


class _FakeDeviceTensor:
    """Wraps a real CPU tensor but reports an arbitrary ``device``.

    Lets a test exercise the ``weights() -> .to(g.device)`` path (the bug: the
    old implementation hardcoded ``.cpu()`` on the return value and silently
    dropped the caller's device) without requiring a second physical device , 
    "meta" stands in for e.g. "cuda:0".
    """

    def __init__(self, tensor: torch.Tensor, device: torch.device) -> None:
        self._t = tensor
        self.device = device

    def __getattr__(self, name):
        return getattr(self._t, name)


def test_weights_moved_to_gs_device_not_hardcoded_cpu():
    g = _FakeDeviceTensor(torch.tensor([0.0, 0.1, 0.2, 0.3]), torch.device("meta"))
    n = RunningNormalizer(beta=1.0, log_z=0.0, window=8)
    w = n.weights(g)
    assert w.device == torch.device("meta")
    assert w.dtype == torch.float32


def test_weights_raises_on_non_finite_reward():
    n = RunningNormalizer(beta=1.0, log_z=0.0, window=8)
    with pytest.raises(ValueError, match="non-finite"):
        n.weights(torch.tensor([0.0, float("nan"), 1.0]))


def test_state_dict_roundtrip():
    n = RunningNormalizer(beta=3.0, log_z=0.7, window=5, cap=4.0)
    n.weights(torch.tensor([0.1, 0.2]))
    m = RunningNormalizer(beta=0.0, log_z=0.0)
    m.load_state_dict(n.state_dict())
    g = torch.tensor([0.3, 0.0])
    assert torch.allclose(n.weights(g), m.weights(g))


def test_calibrate_beta_hits_ess_target():
    g = torch.rand(1024, generator=torch.Generator().manual_seed(0))
    beta, log_z = calibrate_beta(g, ess_target_frac=0.5)
    w = torch.softmax(beta * g, 0)
    assert ess_fraction(w) == pytest.approx(0.5, abs=0.02)
    assert log_z == pytest.approx(float(torch.logsumexp(beta * g, 0) - math.log(1024)))


def test_calibrate_beta_constant_pool_is_uniform():
    beta, log_z = calibrate_beta(torch.zeros(64), ess_target_frac=0.5)
    assert beta == 0.0
    assert log_z == pytest.approx(0.0)


def test_ess_fraction_accepts_unnormalized_weights():
    w = torch.tensor([1.0, 1.0, 2.0])
    assert ess_fraction(w) == pytest.approx(ess_fraction(w / w.sum()))


def test_pareto_khat_heavy_tail():
    rng = np.random.default_rng(0)
    w = rng.pareto(2.0, size=4000) + 1.0  # GPD tail shape 1/2
    assert 0.3 < pareto_khat(torch.tensor(np.log(w))) < 0.75


def test_pareto_khat_light_tail():
    rng = np.random.default_rng(1)
    lw = rng.normal(0.0, 0.1, size=4000)
    assert pareto_khat(torch.tensor(lw)) < 0.3


def test_pareto_khat_too_few_is_nan():
    assert math.isnan(pareto_khat(torch.zeros(10)))
