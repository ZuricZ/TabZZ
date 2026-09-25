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


def test_reinforce_grad_matches_policy_gradient_direction():
    """Gradient direction: high-reward datasets increase their log-prob."""
    torch.manual_seed(0)
    B = 8
    # phi is a 1-D parameter; log_prob_i = -0.5 * (z_i - phi)^2 (Gaussian)
    # So d log_p_i / d phi = (z_i - phi)
    phi = torch.tensor(0.0, requires_grad=True)
    z = torch.linspace(-2.0, 2.0, B)
    log_probs = -0.5 * (z - phi) ** 2  # (B,) — grad-carrying
    excess = z.detach().clone()  # reward = z (higher z = harder dataset)

    pseudo = reinforce_grad(log_probs, excess)
    pseudo.sum().backward()

    # REINFORCE gradient: sum_i (z_i - z_bar) * (z_i - phi=0)
    # = sum_i (z_i - z_bar) * z_i  (since phi=0 => d log_p_i / d phi = z_i)
    # = sum_i z_i^2 - z_bar * sum_i z_i = sum_i z_i^2 - n * z_bar^2 >= 0
    # (variance of z, always non-negative)
    expected = ((z - z.mean()) * z).sum()
    assert phi.grad is not None
    assert torch.isclose(phi.grad, expected, atol=1e-5)


def test_variance_reduction_lowers_gradient_variance():
    """Batch-mean baseline reduces variance of the REINFORCE gradient estimate."""
    torch.manual_seed(42)
    B = 64
    n_trials = 200
    var_with_baseline = []
    var_without_baseline = []

    for seed in range(n_trials):
        torch.manual_seed(seed)
        phi = torch.zeros(1, requires_grad=True)
        log_probs = phi.expand(B)
        excess = torch.randn(B) + 1.0  # non-zero mean reward

        # With baseline (reinforce_grad already uses batch-mean baseline)
        pseudo = reinforce_grad(log_probs, excess)
        pseudo.sum().backward()
        var_with_baseline.append(phi.grad.item() ** 2)

        # Without baseline (raw reward, no mean subtraction)
        phi2 = torch.zeros(1, requires_grad=True)
        raw_pseudo = excess.detach() * (phi2.expand(B) + 1)
        raw_pseudo.sum().backward()
        var_without_baseline.append(phi2.grad.item() ** 2)

    # Baseline version should have lower expected squared gradient (= lower variance
    # since both have same mean)
    assert sum(var_with_baseline) < sum(var_without_baseline)


def test_reinforce_grad_mean_is_batch_size_invariant():
    """The correct (mean) reduction gives a batch-size-invariant phi gradient;
    replicating the batch leaves the mean gradient unchanged."""
    z = torch.tensor([-1.0, 0.0, 1.0, 2.0])
    phi = torch.tensor(0.0, requires_grad=True)
    log_probs = -0.5 * (z - phi) ** 2
    reinforce_grad(log_probs, z.clone()).mean().backward()
    g1 = phi.grad.clone()

    phi2 = torch.tensor(0.0, requires_grad=True)
    z2 = z.repeat(3)  # 3x the batch, same distribution
    log_probs2 = -0.5 * (z2 - phi2) ** 2
    reinforce_grad(log_probs2, z2.clone()).mean().backward()
    assert torch.isclose(phi2.grad, g1, atol=1e-5)


def test_guard_penalty_kl_scales_as_inverse_beta():
    """The trust-region KL term's phi-gradient scales as 1/effective_beta."""
    from tabzz.config.base import LearnableHPConfig, PriorConfig
    from tabzz.priors.learnable_hp_prior import LearnableHPPrior
    from tabzz.training.scheme.adversaries import guard_penalty

    prior = LearnableHPPrior(cfg=LearnableHPConfig(), prior_cfg=PriorConfig(task="regression"),
                             device="cpu")
    # Nudge phi off phi_0 so KL>0; zero the entropy term so only KL contributes.
    guard = LearnableHPConfig(kl_scale=1.0, entropy_weight=0.0)
    key = next(iter(prior.phi))
    with torch.no_grad():
        prior.phi[key] += 0.5

    def kl_grad_norm(beta):
        for p in prior.phi.values():
            if p.grad is not None:
                p.grad = None
        penalty, _ = guard_penalty(prior.phi, prior.phi_0, guard, beta)
        penalty.backward()
        return sum(p.grad.norm().item() for p in prior.phi.values() if p.grad is not None)

    g1 = kl_grad_norm(1.0)
    g2 = kl_grad_norm(2.0)
    assert g1 > 0 and abs(g2 - g1 / 2.0) < 1e-4 * g1


def test_guard_penalty_clamps_effective_beta_at_guard_beta_max():
    """I3: the ESS-solved beta can reach 1e4; without a clamp the KL term is
    divided by 1e4 and the trust region is effectively erased. The penalty at
    a saturated beta must equal the penalty at guard_beta_max."""
    from tabzz.config.base import LearnableHPConfig, PriorConfig
    from tabzz.priors.learnable_hp_prior import LearnableHPPrior
    from tabzz.training.scheme.adversaries import guard_penalty

    prior = LearnableHPPrior(cfg=LearnableHPConfig(), prior_cfg=PriorConfig(task="regression"),
                             device="cpu")
    key = next(iter(prior.phi))
    with torch.no_grad():
        prior.phi[key] += 0.5

    guard = LearnableHPConfig(kl_scale=1.0, entropy_weight=0.0, guard_beta_max=10.0)
    penalty_saturated, _ = guard_penalty(prior.phi, prior.phi_0, guard, 1e4)
    penalty_at_max, _ = guard_penalty(prior.phi, prior.phi_0, guard, guard.guard_beta_max)
    assert torch.isclose(penalty_saturated, penalty_at_max)
