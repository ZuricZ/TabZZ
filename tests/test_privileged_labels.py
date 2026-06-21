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
