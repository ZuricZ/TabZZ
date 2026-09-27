"""Oracle re-draws: fixed causes/weights/trees/columns, fresh noise per draw."""

import torch

from tabzz.adapters.oracle_samples import (
    FitOnceTree,
    oracle_to_target_space,
    sample_with_oracle,
)
from tabzz.adapters.scm_factory import _build_scm, _force_serial_tree_fits
from tabzz.utils.seed import seed_all


def _scm(prior_type: str, **hp):
    scm = _build_scm(prior_type, hp, seq_len=64, num_features=4, device="cpu")
    return _force_serial_tree_fits(scm)


def test_mlp_zero_noise_gives_identical_draws():
    seed_all(0)
    X, y, y_orc = sample_with_oracle(_scm("mlp_scm", noise_std=0.0), n_oracle=8)
    assert X.shape == (64, 4) and y.shape == (64,) and y_orc.shape == (64, 8)
    assert torch.allclose(y_orc, y.unsqueeze(-1).expand_as(y_orc), atol=1e-5)


def test_tree_zero_noise_gives_identical_draws():
    seed_all(0)
    X, y, y_orc = sample_with_oracle(_scm("tree_scm", noise_std=0.0), n_oracle=8)
    assert X.shape == (64, 4) and y_orc.shape == (64, 8)
    assert torch.allclose(y_orc, y.unsqueeze(-1).expand_as(y_orc), atol=1e-5)


def test_tree_fits_each_layer_once():
    seed_all(0)
    scm = _scm("tree_scm", noise_std=0.1)
    sample_with_oracle(scm, n_oracle=16)
    wrappers = [m for m in scm.modules() if isinstance(m, FitOnceTree)]
    assert wrappers and all(w.n_fits == 1 for w in wrappers)


def test_noise_makes_draws_differ():
    seed_all(0)
    _, _, y_orc = sample_with_oracle(_scm("mlp_scm", noise_std=0.1), n_oracle=16)
    assert float(y_orc.std(dim=-1).mean()) > 0.0


def test_non_causal_mlp_runs():
    seed_all(0)
    X, y, y_orc = sample_with_oracle(_scm("mlp_scm", noise_std=0.1, is_causal=False), n_oracle=4)
    assert X.shape[0] == 64 and y_orc.shape == (64, 4) and torch.isfinite(y_orc).all()


def test_target_space_standardizes_by_context():
    torch.manual_seed(0)
    y_raw = 3.0 + 2.0 * torch.randn(64)
    z = oracle_to_target_space(y_raw.unsqueeze(-1), y_raw, train_size=32)[:, 0]
    assert abs(float(z[:32].mean())) < 1e-5
    assert abs(float(z[:32].std(unbiased=False)) - 1.0) < 1e-4
