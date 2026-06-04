import torch
import pytest
from tabzz.priors.tilt import snis_weights, beta_from_kl_budget, tilted_objective


def test_snis_weights_sum_to_one():
    excess = torch.tensor([0.1, 0.5, 1.2, 0.3])
    w = snis_weights(excess, beta=1.0)
    assert torch.allclose(w.sum(), torch.tensor(1.0), atol=1e-6)


def test_snis_weights_beta_zero_uniform():
    excess = torch.tensor([0.1, 2.0, 0.5, 1.0])
    w = snis_weights(excess, beta=0.0)
    expected = torch.full((4,), 0.25)
    assert torch.allclose(w, expected, atol=1e-6)


def test_snis_weights_concentrates_on_max():
    excess = torch.tensor([0.0, 0.0, 10.0, 0.0])
    w = snis_weights(excess, beta=10.0)
    assert w[2] > 0.99


def test_snis_weights_no_grad():
    excess = torch.tensor([1.0, 2.0, 3.0], requires_grad=False)
    w = snis_weights(excess, beta=1.0)
    assert not w.requires_grad


def test_tilted_objective_beta_zero_is_plain_mean():
    losses = torch.tensor([1.0, 2.0, 3.0, 4.0])
    excess = losses  # ℓ★ = 0
    obj = tilted_objective(losses, excess, beta=0.0)
    assert torch.allclose(obj, losses.mean(), atol=1e-5)


def test_beta_from_kl_budget_positive():
    excess = torch.tensor([0.0, 0.5, 1.0, 2.0, 0.2])
    beta = beta_from_kl_budget(excess, target_kl=0.1)
    assert beta >= 0


def test_beta_from_kl_budget_zero_budget_returns_zero():
    excess = torch.tensor([0.0, 0.5, 1.0])
    beta = beta_from_kl_budget(excess, target_kl=0.0)
    assert beta == 0.0
