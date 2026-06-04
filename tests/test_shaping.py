import torch
from tabzz.priors.shaping import reinforce_grad


def test_reinforce_grad_shape():
    B = 6
    log_probs = torch.randn(B, requires_grad=True)
    excess = torch.tensor([0.1, 0.5, 1.2, 0.0, 0.8, 0.3])
    grad = reinforce_grad(log_probs, excess)
    assert grad.shape == log_probs.shape


def test_reinforce_grad_zero_excess_no_signal():
    B = 4
    log_probs = torch.zeros(B, requires_grad=True)
    excess = torch.zeros(B)
    grad = reinforce_grad(log_probs, excess)
    # All rewards equal mean baseline, so (g_i - g_bar) = 0 for all i
    assert torch.allclose(grad, torch.zeros(B), atol=1e-6)


def test_reinforce_grad_high_reward_positive_grad():
    """Dataset with highest excess pushes its log_prob up (positive gradient)."""
    B = 4
    log_probs = torch.zeros(B, requires_grad=True)
    excess = torch.tensor([0.0, 0.0, 5.0, 0.0])  # dataset 2 is hardest
    grad = reinforce_grad(log_probs, excess)
    # Dataset 2: (g_2 - g_bar) > 0 → its log_prob should be pushed up
    assert grad[2] > 0
    # Others: (g_i - g_bar) < 0 → their log_probs should be pushed down
    assert (grad[[0, 1, 3]] < 0).all()


def test_reinforce_grad_backward_populates_grads():
    B = 4
    log_probs = torch.randn(B, requires_grad=True)
    excess = torch.tensor([0.1, 0.5, 1.0, 0.2])
    pseudo_loss = reinforce_grad(log_probs, excess)
    pseudo_loss.sum().backward()
    assert log_probs.grad is not None
