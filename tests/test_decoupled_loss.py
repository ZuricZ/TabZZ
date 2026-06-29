import torch

from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.losses.decoupled import DecoupledLoss, split_decoupled


def _const_pred(B, test, m, signal_c, noise_c):
    # Build a (B, test, 2m) prediction whose signal head is the point mass at
    # signal_c and noise head the point mass at noise_c (all quantiles equal).
    signal_q = torch.full((B, test, m), float(signal_c))
    noise_q = torch.full((B, test, m), float(noise_c))
    return torch.cat([signal_q, noise_q], dim=-1)


def _batch_with_signal(B, T, train, y, f):
    return SyntheticBatch(
        X=torch.zeros(B, T, 3),
        y=y,
        d=torch.full((B,), 3, dtype=torch.long),
        seq_lens=torch.full((B,), T, dtype=torch.long),
        train_sizes=torch.full((B,), train, dtype=torch.long),
        task="regression",
        f_signal=f,
    )


def test_split_decoupled_halves():
    pred = torch.randn(2, 5, 2 * 99)
    sig, noi = split_decoupled(pred, 99)
    assert sig.shape == (2, 5, 99)
    assert noi.shape == (2, 5, 99)
    assert torch.equal(sig, pred[..., :99])
    assert torch.equal(noi, pred[..., 99:])


def test_decoupled_loss_returns_unreduced_B():
    B, T, train, m = 3, 12, 6, 99
    y = torch.randn(B, T)
    f = torch.randn(B, T)
    batch = _batch_with_signal(B, T, train, y, f)
    pred = torch.randn(B, T - train, 2 * m)
    loss = DecoupledLoss(num_quantiles=m, num_conv_samples=16)
    out = loss(pred, batch)
    assert out.shape == (B,)
    assert torch.isfinite(out).all()


def test_decoupled_loss_exact_components():
    # Signal head = point mass at f (constant f), noise = point mass 0.
    # Two EXACT properties (avoid the quantile-integral tail truncation that makes
    # the noise term only approximately |eps|):
    #   (1) obs-only loss (lambda_f=lambda_nu=0): convolution is the point mass at
    #       f, so its energy CRPS is exactly |f - y| = 3.
    #   (2) the signal term is exactly 0 (point mass at f scored against f), so
    #       cranking lambda_f does not change the loss.
    B, T, train, m = 2, 8, 4, 51
    f_val, y_val = 2.0, 5.0
    y = torch.full((B, T), y_val)
    f = torch.full((B, T), f_val)
    batch = _batch_with_signal(B, T, train, y, f)
    pred = _const_pred(B, T - train, m, signal_c=f_val, noise_c=0.0)

    loss_obs = DecoupledLoss(num_quantiles=m, lambda_f=0.0, lambda_nu=0.0, num_conv_samples=8)
    torch.manual_seed(0)
    out_obs = loss_obs(pred, batch)
    assert torch.allclose(out_obs, torch.full((B,), 3.0), atol=1e-5)

    loss_sig = DecoupledLoss(num_quantiles=m, lambda_f=1000.0, lambda_nu=0.0, num_conv_samples=8)
    torch.manual_seed(0)
    out_sig = loss_sig(pred, batch)
    assert torch.allclose(out_sig, out_obs, atol=1e-5)  # signal term contributes exactly 0


def test_requires_f_signal():
    B, T, train, m = 2, 8, 4, 51
    batch = SyntheticBatch(
        X=torch.zeros(B, T, 3),
        y=torch.randn(B, T),
        d=torch.full((B,), 3, dtype=torch.long),
        seq_lens=torch.full((B,), T, dtype=torch.long),
        train_sizes=torch.full((B,), train, dtype=torch.long),
        task="regression",  # f_signal defaults None
    )
    pred = torch.randn(B, T - train, 2 * m)
    loss = DecoupledLoss(num_quantiles=m)
    import pytest

    with pytest.raises(ValueError, match="requires batch.f_signal"):
        loss(pred, batch)


def test_components_match_weighted_call():
    B, T, train, m = 3, 12, 6, 99
    y = torch.randn(B, T)
    f = torch.randn(B, T)
    batch = _batch_with_signal(B, T, train, y, f)
    pred = torch.randn(B, T - train, 2 * m)
    loss = DecoupledLoss(num_quantiles=m, lambda_f=1.0, lambda_nu=0.1, num_conv_samples=16)
    torch.manual_seed(0)
    c = loss.components(pred, batch)
    assert set(c) == {"obs", "signal", "noise"}
    assert all(c[k].shape == (B,) for k in c)
    torch.manual_seed(0)
    total = loss(pred, batch)
    expected = c["obs"] + 1.0 * c["signal"] + 0.1 * c["noise"]
    assert torch.allclose(total, expected, atol=1e-6)


def test_noise_head_enters_the_convolution():
    # Both heads must combine in q^y = Q^f ∗ Q^ν. With y == f (signal exact), a
    # point-mass noise head gives obs CRPS 0, but a DISPERSED noise head must give
    # strictly positive obs CRPS. This catches a bug that drops Q^ν from the
    # convolution (e.g. y_s = f_s instead of f_s + eps_s) — which every other test
    # would miss because they use a point-mass (zero) noise head.
    B, T, train, m = 2, 8, 4, 51
    val = 1.0
    y = torch.full((B, T), val)
    f = torch.full((B, T), val)
    batch = _batch_with_signal(B, T, train, y, f)
    # obs-only loss (lambda_f = lambda_nu = 0) so we isolate the convolution term.
    loss = DecoupledLoss(num_quantiles=m, lambda_f=0.0, lambda_nu=0.0, num_conv_samples=64)

    pred_point = _const_pred(B, T - train, m, signal_c=val, noise_c=0.0)
    signal_q = torch.full((B, T - train, m), val)
    spread = torch.linspace(-1.0, 1.0, m).reshape(1, 1, m).expand(B, T - train, m).contiguous()
    pred_spread = torch.cat([signal_q, spread], dim=-1)

    torch.manual_seed(0)
    obs_point = loss(pred_point, batch)
    torch.manual_seed(0)
    obs_spread = loss(pred_spread, batch)

    assert torch.allclose(obs_point, torch.zeros(B), atol=1e-6)
    assert (obs_spread > 0.05).all()
