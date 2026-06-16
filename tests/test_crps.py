# tests/test_crps.py
import torch
from tabzz.losses.crps import CRPSLoss, crps_from_quantiles, crps_scorer
from tabzz.interfaces.scoring import ScoringRule
from tabzz.interfaces.dataset import SyntheticBatch


def _crps_brute(q, y):
    # Energy form on the quantile sample: E|Z-y| - 0.5 E|Z-Z'|
    m = q.shape[-1]
    term1 = (q - y.unsqueeze(-1)).abs().mean(dim=-1)
    z = q.unsqueeze(-1)
    zp = q.unsqueeze(-2)
    term2 = 0.5 * (z - zp).abs().mean(dim=(-1, -2))
    return term1 - term2


def _make_reg_batch(B=3, T=20, m=99, train_n=14):
    q = torch.cumsum(torch.rand(B, T - train_n, m) + 0.1, dim=-1)  # monotone preds
    y = torch.randn(B, T)
    batch = SyntheticBatch(
        X=torch.randn(B, T, 4),
        y=y,
        d=torch.full((B,), 4, dtype=torch.long),
        seq_lens=torch.full((B,), T, dtype=torch.long),
        train_sizes=torch.full((B,), train_n, dtype=torch.long),
        task="regression",
    )
    return q, batch


def test_crps_loss_is_scoring_rule():
    loss = CRPSLoss(num_quantiles=99)
    assert isinstance(loss, ScoringRule)
    assert loss.is_strictly_proper is True


def test_crps_shape_and_nonneg():
    q, batch = _make_reg_batch()
    loss = CRPSLoss(num_quantiles=99)
    out = loss(q, batch)
    assert out.shape == (3,)
    assert (out >= 0).all()


def test_crps_sharp_at_truth_is_near_zero():
    # all quantiles equal the true value => CRPS 0
    B, M, m = 2, 4, 99
    y_val = 1.234
    q = torch.full((B, M, m), y_val)
    tau = torch.linspace(0, 1, m + 2)[1:-1]
    y = torch.full((B, M), y_val)
    crps = crps_from_quantiles(q, y, tau)
    assert crps.abs().max().item() < 1e-5


def test_crps_matches_energy_form():
    torch.manual_seed(0)
    B, M, m = 2, 3, 199
    q = torch.cumsum(torch.rand(B, M, m) + 0.05, dim=-1)
    y = torch.randn(B, M)
    tau = torch.linspace(0, 1, m + 2)[1:-1]
    approx = crps_from_quantiles(q, y, tau)
    brute = _crps_brute(q, y)
    assert torch.allclose(approx, brute, rtol=0.05, atol=0.02)


def test_crps_backprops_to_quantiles():
    B, M, m = 2, 3, 99
    q = torch.cumsum(torch.rand(B, M, m) + 0.05, dim=-1).requires_grad_(True)
    y = torch.randn(B, M)
    tau = torch.linspace(0, 1, m + 2)[1:-1]
    crps_from_quantiles(q, y, tau).sum().backward()
    assert q.grad is not None and (q.grad.abs().sum() > 0)


def test_crps_scorer_matches_torch():
    import numpy as np
    torch.manual_seed(0)
    m = 99
    q = torch.cumsum(torch.rand(5, m) + 0.05, dim=-1)
    y = torch.randn(5)
    tau = torch.linspace(0, 1, m + 2)[1:-1]
    torch_val = crps_from_quantiles(q, y, tau).numpy()
    np_val = crps_scorer(q.numpy(), y.numpy(), tau.numpy())
    assert np.allclose(torch_val, np_val, atol=1e-5)


def test_ridge_not_implemented():
    import pytest
    with pytest.raises(NotImplementedError):
        CRPSLoss(num_quantiles=99, eta=0.1)
