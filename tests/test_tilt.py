import torch

from tabzz.priors.tilt import beta_from_kl_budget, snis_weights, tilted_objective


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


def test_solve_beta_reaches_target_for_small_g():
    """g in CRPS units (~0.03) needs beta far above the old cap of 20 (audit F4)."""
    from tabzz.priors.tilt import ess_fraction, snis_weights, solve_beta_for_ess

    g = torch.linspace(0.0, 0.06, 16)
    beta = solve_beta_for_ess(g, target_frac=0.5)
    assert beta > 20.0
    assert abs(ess_fraction(snis_weights(g, beta)) - 0.5) < 0.02


def test_solve_beta_constant_g_returns_zero():
    from tabzz.priors.tilt import solve_beta_for_ess

    assert solve_beta_for_ess(torch.full((8,), 0.3), target_frac=0.5) == 0.0


def test_solve_beta_saturates():
    """A spread too small to reach the target within beta_max returns ~beta_max."""
    from tabzz.priors.tilt import ess_fraction, snis_weights, solve_beta_for_ess

    g = torch.tensor([0.0, 1e-10, 2e-10, 3e-10])
    beta = solve_beta_for_ess(g, target_frac=0.5, beta_max=1e4)
    assert beta > 0.99e4
    assert ess_fraction(snis_weights(g, beta)) > 0.55


def test_ess_fraction_uniform_is_one():
    from tabzz.priors.tilt import ess_fraction

    assert abs(ess_fraction(torch.full((10,), 0.1)) - 1.0) < 1e-6


def test_solve_beta_monotone_in_target():
    """For fixed non-constant g, solve_beta_for_ess is monotone decreasing in target_frac."""
    from tabzz.priors.tilt import solve_beta_for_ess

    g = torch.tensor([0.0, 0.1, 0.2, 1.0])
    beta_high = solve_beta_for_ess(g, target_frac=0.8)
    beta_low = solve_beta_for_ess(g, target_frac=0.5)
    assert beta_high <= beta_low
