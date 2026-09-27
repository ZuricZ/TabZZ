"""Oracle re-draws: fixed causes/weights/trees/columns, fresh noise per draw."""

import pytest
import torch
import torch.nn as nn

from tabzz.adapters.oracle_samples import (
    FitOnceTree,
    oracle_to_target_space,
    sample_with_oracle,
)
from tabzz.adapters.scm_factory import _build_scm, _force_serial_tree_fits
from tabzz.adapters.upstream_hp import sample_upstream_hp_dicts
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


# Upstream-sampled HPs wrap every activation in StdScaleLayer + RandomScaleLayer, whose state is
# fitted lazily on the first call; the nn.Tanh fallback above never exercises that path.
_N_UPSTREAM = 6


def _upstream_hps() -> list[dict]:
    seed_all(1)
    return sample_upstream_hp_dicts(_N_UPSTREAM, 3, device="cpu")


def _scm_hp(prior_type: str, hp: dict):
    with torch.no_grad():
        return _force_serial_tree_fits(_build_scm(prior_type, hp, 64, 4, "cpu"))


def _std_scalers(scm) -> list[nn.Module]:
    return [m for m in scm.modules() if type(m).__name__ == "StdScaleLayer"]


@pytest.mark.parametrize("i", range(_N_UPSTREAM))
def test_draw0_bit_identical_to_upstream_forward_mlp(i):
    hp = _upstream_hps()[i]
    seed_all(100 + i)
    scm_ref = _scm_hp("mlp_scm", hp)
    assert _std_scalers(scm_ref), "upstream HPs should carry lazily fitted StdScaleLayers"
    with torch.no_grad():
        X_ref, y_ref = scm_ref()
    seed_all(100 + i)
    X, y, _ = sample_with_oracle(_scm_hp("mlp_scm", hp), n_oracle=4)
    assert torch.equal(X, X_ref) and torch.equal(y, y_ref)


def test_draw0_bit_identical_to_upstream_forward_tree():
    hp = _upstream_hps()[0]
    seed_all(7)
    with torch.no_grad():
        X_ref, y_ref = _scm_hp("tree_scm", hp)()
    seed_all(7)
    X, y, _ = sample_with_oracle(_scm_hp("tree_scm", hp), n_oracle=4)
    assert torch.equal(X, X_ref) and torch.equal(y, y_ref)


def test_upstream_hps_zero_noise_oracle_equals_nonconstant_y():
    # Non-constancy alone is not enough: StdScaleLayer fitted across identical draws divides
    # rounding residuals by 1e-6 and yields a non-constant but meaningless y. So y must also
    # match the upstream forward.
    non_constant = 0
    for i, hp in enumerate(_upstream_hps()):
        hp0 = {**hp, "noise_std": 0.0}
        seed_all(200 + i)
        with torch.no_grad():
            _, y_ref = _scm_hp("mlp_scm", hp0)()
        seed_all(200 + i)
        X, y, y_orc = sample_with_oracle(_scm_hp("mlp_scm", hp0), n_oracle=5)
        if bool((y_ref == -100.0).all()):
            continue  # upstream NaN fallback, nothing to compare
        assert torch.allclose(y, y_ref, rtol=1e-5, atol=1e-6), i
        assert torch.allclose(y_orc, y.unsqueeze(-1).expand_as(y_orc), rtol=1e-4, atol=1e-5), i
        non_constant += int(float(y.std()) > 1e-3)
    assert non_constant >= 2


def test_std_scalers_fitted_on_rows_not_draws():
    hp = _upstream_hps()[0]
    seed_all(3)
    scm = _scm_hp("mlp_scm", hp)
    sample_with_oracle(scm, n_oracle=6)
    scalers = _std_scalers(scm)
    assert scalers and all(m.mean.dim() == 2 and m.mean.shape[0] == 1 for m in scalers)


class _InfOnBatched(nn.Module):
    def forward(self, x):
        return torch.full_like(x, float("inf")) if x.dim() == 3 else x


def test_infinite_oracle_draws_become_nan():
    seed_all(0)
    scm = _scm("mlp_scm", noise_std=0.1, is_causal=False)
    scm.layers[-1] = nn.Sequential(scm.layers[-1], _InfOnBatched())
    _, y, y_orc = sample_with_oracle(scm, n_oracle=4)
    assert torch.isfinite(y).all() and torch.isnan(y_orc).all()


def test_chunked_draws_match_shape_and_are_independent():
    seed_all(0)
    _, _, y_orc = sample_with_oracle(_scm("mlp_scm", noise_std=0.1), n_oracle=37)
    assert y_orc.shape == (64, 37)
    assert float((y_orc[:, :16] - y_orc[:, 16:32]).abs().mean()) > 0.0
