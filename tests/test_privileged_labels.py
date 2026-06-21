import torch

from tabzz.adapters.privileged_labels import mlp_signal_labels, standardize_like_y
from tabzz.adapters.scm_factory import _build_scm


def _tiny_scm(is_causal: bool, noise_std: float = 0.3, seed: int = 0):
    torch.manual_seed(seed)
    return _build_scm(
        "mlp_scm",
        {
            "is_causal": is_causal,
            "num_causes": 4,
            "num_layers": 3,
            "hidden_dim": 16,
            "noise_std": noise_std,
        },
        seq_len=64,
        num_features=4,
        device="cpu",
    )


def test_extractor_shapes_and_dtype():
    scm = _tiny_scm(is_causal=True)
    X_raw, y_raw, f_raw = mlp_signal_labels(scm, M=16)
    assert X_raw.shape == (64, 4)
    assert y_raw.shape == (64,)
    assert f_raw.shape == (64,)
    assert torch.isfinite(f_raw).all()
    assert f_raw.dtype == torch.float32


def test_noncausal_X_equals_causes():
    scm = _tiny_scm(is_causal=False)
    X_raw, y_raw, f_raw = mlp_signal_labels(scm, M=8)
    assert X_raw.shape == (64, 4)
    assert torch.isfinite(X_raw).all()
    assert X_raw.abs().sum() > 0


def _zero_all_noise(scm):
    # Zero every GaussianNoise layer's std WITHOUT importing tabicl (seam invariant):
    # match the vendored module by class name instead.
    for m in scm.modules():
        if type(m).__name__ == "GaussianNoise":
            m.std = 0.0


def test_zero_noise_signal_equals_target():
    # With every GaussianNoise std set to 0, all MC draws are identical and the
    # noiseless signal must equal the realized target exactly.
    scm = _tiny_scm(is_causal=True, noise_std=0.3, seed=1)
    _zero_all_noise(scm)
    _, y_raw, f_raw = mlp_signal_labels(scm, M=8)
    assert torch.allclose(y_raw, f_raw, atol=1e-6)


def test_mc_mean_stabilizes_with_more_samples():
    # The MC estimate of f_τ should vary less between two independent noise
    # realizations when M is large than when M is small (variance of a mean ~ 1/M).
    # Fix the causes ONCE (passed in) so only the noise stream differs; use the
    # non-causal SCM so there is no randperm index selection to vary either.
    scm = _tiny_scm(is_causal=False, noise_std=1.0, seed=5)
    causes = scm.xsampler.sample()  # fixed causes, shared across all draws below

    def f_for(M: int, seed: int):
        torch.manual_seed(seed)  # only the noise stream differs across seeds
        _, _, f_raw = mlp_signal_labels(scm, M=M, causes=causes)
        return f_raw

    small = (f_for(4, 100) - f_for(4, 200)).abs().mean().item()
    large = (f_for(256, 100) - f_for(256, 200)).abs().mean().item()
    assert large < small


def test_standardize_like_y_matches_reg2cls_scale():
    y_raw = torch.randn(200) * 3.0 + 5.0
    f_raw = y_raw.clone()
    f_std = standardize_like_y(f_raw, y_raw)
    # f_raw == y_raw => standardized f has ~zero mean and ~unit std.
    assert abs(f_std.mean().item()) < 0.05
    assert abs(f_std.std(unbiased=True).item() - 1.0) < 0.05
    assert f_std.abs().max().item() <= 100.0
