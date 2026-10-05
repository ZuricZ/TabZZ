import torch

from tabzz.priors.degenerate import is_degenerate


def test_constant_target_is_degenerate():
    assert is_degenerate(torch.rand(10, 3), torch.zeros(10), 5, 1e-3, "regression")


def test_nonfinite_is_degenerate():
    y = torch.rand(10)
    y[3] = float("nan")
    assert is_degenerate(torch.rand(10, 3), y, 5, 1e-3, "regression")


def test_normal_is_not_degenerate():
    assert not is_degenerate(torch.rand(10, 3), torch.randn(10), 5, 1e-3, "regression")
