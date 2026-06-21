import torch

from tabzz.losses.decoupled_head import DecoupledHead


def test_output_shape_is_2m():
    head = DecoupledHead(d_model=16, num_quantiles=99)
    src = torch.randn(3, 20, 16)          # (B, T, d_model)
    out = head(src)
    assert out.shape == (3, 20, 2 * 99)


def test_both_halves_non_crossing():
    head = DecoupledHead(d_model=16, num_quantiles=99)
    src = torch.randn(2, 10, 16)
    out = head(src)
    signal_q = out[..., :99]
    noise_q = out[..., 99:]
    assert (signal_q[..., 1:] - signal_q[..., :-1] >= -1e-5).all()
    assert (noise_q[..., 1:] - noise_q[..., :-1] >= -1e-5).all()


def test_noise_head_is_per_dataset_identical_across_rows():
    # Q^ν is conditioned on the whole dataset (pooled), so its quantiles must be
    # identical across rows within a dataset.
    head = DecoupledHead(d_model=16, num_quantiles=51)
    src = torch.randn(2, 12, 16)
    out = head(src)
    noise_q = out[..., 51:]               # (B, T, m)
    assert torch.allclose(noise_q[:, 0, :], noise_q[:, 7, :], atol=1e-6)
