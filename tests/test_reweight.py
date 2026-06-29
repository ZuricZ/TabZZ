import torch

from tabzz.training.reweight import reweight_loss


def test_reweight_uniform_weights_equals_mean():
    losses = torch.tensor([1.0, 2.0, 3.0, 4.0])
    weights = torch.full((4,), 0.25)
    result = reweight_loss(losses, weights)
    assert torch.allclose(result, losses.mean(), atol=1e-6)


def test_reweight_concentrates_on_one():
    losses = torch.tensor([1.0, 2.0, 10.0, 1.0])
    weights = torch.tensor([0.0, 0.0, 1.0, 0.0])
    result = reweight_loss(losses, weights)
    assert torch.allclose(result, torch.tensor(10.0), atol=1e-6)


def test_reweight_propagates_grad():
    losses = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    weights = torch.tensor([0.2, 0.5, 0.3])
    result = reweight_loss(losses, weights)
    result.backward()
    assert losses.grad is not None
    assert torch.allclose(losses.grad, weights, atol=1e-6)
