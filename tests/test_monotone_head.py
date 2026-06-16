# tests/test_monotone_head.py
import torch
from tabzz.losses.monotone_head import MonotoneQuantileHead


def test_output_shape():
    head = MonotoneQuantileHead(d_model=16, num_quantiles=999)
    src = torch.randn(4, 5, 16)        # (B, M, d_model)
    q = head(src)
    assert q.shape == (4, 5, 999)


def test_monotone_under_random_weights():
    torch.manual_seed(0)
    head = MonotoneQuantileHead(d_model=16, num_quantiles=99)
    for p in head.parameters():       # randomize away from init
        torch.nn.init.normal_(p, std=2.0)
    q = head(torch.randn(8, 3, 16))
    diffs = q[..., 1:] - q[..., :-1]
    assert (diffs >= -1e-6).all()      # non-decreasing => crossing rate 0


def test_crossing_rate_is_zero():
    head = MonotoneQuantileHead(d_model=8, num_quantiles=999)
    q = head(torch.randn(16, 4, 8))
    crossings = (q[..., 1:] < q[..., :-1]).float().mean()
    assert crossings.item() == 0.0


def test_median_recovered_at_center():
    head = MonotoneQuantileHead(d_model=8, num_quantiles=99)
    src = torch.randn(2, 3, 8)
    q = head(src)
    center = (99 - 1) // 2             # index of the median quantile
    # at the center index the value equals the head's median branch exactly
    assert torch.allclose(q[..., center], head.last_median.squeeze(-1), atol=1e-6)


def test_gradient_flows_to_all_increments():
    head = MonotoneQuantileHead(d_model=8, num_quantiles=99)
    src = torch.randn(2, 3, 8, requires_grad=True)
    head(src).sum().backward()
    assert src.grad is not None and torch.isfinite(src.grad).all()
    assert (src.grad.abs().sum(dim=(0, 1)) > 0).all()


def test_requires_odd_quantiles():
    import pytest
    with pytest.raises(ValueError):
        MonotoneQuantileHead(d_model=8, num_quantiles=100)


def test_device_move():
    head = MonotoneQuantileHead(d_model=8, num_quantiles=99).to("cpu")
    q = head(torch.randn(2, 3, 8))
    assert q.device.type == "cpu"
