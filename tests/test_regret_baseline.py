import numpy as np
import pytest
import torch

from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.losses.crps import CRPSLoss
from tabzz.priors.baselines import RegretBaseline
from tabzz.priors.baselines.regret import _HAS_CATBOOST

# Every test here fits real CatBoost/HistGBR GBDTs (~5-19s each) — integration, not unit.
pytestmark = pytest.mark.slow


def _reg_batch(B=3, T=32, H=5, train_n=24):
    return SyntheticBatch(
        X=torch.randn(B, T, H),
        y=torch.randn(B, T),
        d=torch.full((B,), H, dtype=torch.long),
        seq_lens=torch.full((B,), T, dtype=torch.long),
        train_sizes=torch.full((B,), train_n, dtype=torch.long),
        task="regression",
    )


def test_regret_baseline_is_baseline():
    from tabzz.priors.baselines import Baseline

    rb = RegretBaseline(CRPSLoss(num_quantiles=99), num_quantiles=99)
    assert isinstance(rb, Baseline)


def test_regret_baseline_output_shape():
    rb = RegretBaseline(CRPSLoss(num_quantiles=99), num_quantiles=99, num_ref_quantiles=49)
    batch = _reg_batch()
    out = rb(batch)
    assert out.shape == (3,)


def test_regret_baseline_nonneg():
    rb = RegretBaseline(CRPSLoss(num_quantiles=99), num_quantiles=99, num_ref_quantiles=49)
    batch = _reg_batch()
    out = rb(batch)
    assert (out >= 0).all()


def test_regret_baseline_finite():
    rb = RegretBaseline(CRPSLoss(num_quantiles=99), num_quantiles=99, num_ref_quantiles=49)
    batch = _reg_batch()
    out = rb(batch)
    assert torch.isfinite(out).all()


def test_regret_baseline_lower_than_random_model():
    """GBDT score should be lower than a uniformly-random quantile forecast."""
    torch.manual_seed(0)
    rb = RegretBaseline(CRPSLoss(num_quantiles=99), num_quantiles=99, num_ref_quantiles=49)
    batch = _reg_batch(B=4, T=64, H=3, train_n=48)
    ref_score = rb(batch).mean().item()
    # Random quantile forecast: random sorted values over wide range
    rand_score = CRPSLoss(num_quantiles=99)(torch.randn(4, 16, 99) * 10, batch).mean().item()
    assert ref_score < rand_score


def test_regret_baseline_min_train_uses_trivial_floor():
    """Too-few-train datasets fall back to a feature-agnostic Gaussian floor
    (positive, finite) — NOT 0.0, which would claim a perfect reference and bias
    the tilt toward under-identified datasets."""
    rb = RegretBaseline(
        CRPSLoss(num_quantiles=99), num_quantiles=99, num_ref_quantiles=49, min_train_rows=100
    )
    batch = _reg_batch(train_n=10)  # 10 < 100 -> trivial floor
    out = rb(batch)
    assert out.shape == (3,)
    assert torch.isfinite(out).all()
    assert (out > 0).all()


def test_regret_baseline_default_backend_is_catboost_when_available():
    from tabzz.priors.baselines.regret import _HAS_CATBOOST

    rb = RegretBaseline(CRPSLoss(num_quantiles=99), num_quantiles=99)
    assert rb.backend == ("catboost" if _HAS_CATBOOST else "histgbr")


def test_regret_baseline_histgbr_backend_explicit():
    """The HistGBR fallback still produces valid finite, non-negative scores."""
    rb = RegretBaseline(
        CRPSLoss(num_quantiles=99), num_quantiles=99, num_ref_quantiles=49, backend="histgbr"
    )
    # Shape/finiteness/sign don't depend on dataset size — kept small (histgbr's
    # OOF cross_val_predict makes each fit k× more expensive, audit F18).
    out = rb(_reg_batch(B=2, T=16, H=3, train_n=10))
    assert out.shape == (2,)
    assert torch.isfinite(out).all() and (out >= 0).all()


def test_regret_baseline_constant_train_target_does_not_crash():
    """A dataset with a constant train target must not crash CatBoost's
    MultiQuantile fit ("All train targets are equal"); it should fall back
    to the feature-agnostic Gaussian floor instead."""
    torch.manual_seed(0)
    B, T, H, train_n = 3, 32, 5, 24
    y = torch.randn(B, T)
    y[0, :train_n] = 3.0  # constant train target for dataset 0
    batch = SyntheticBatch(
        X=torch.randn(B, T, H),
        y=y,
        d=torch.full((B,), H, dtype=torch.long),
        seq_lens=torch.full((B,), T, dtype=torch.long),
        train_sizes=torch.full((B,), train_n, dtype=torch.long),
        task="regression",
    )
    rb = RegretBaseline(CRPSLoss(num_quantiles=99), num_quantiles=99, num_ref_quantiles=49)
    out = rb(batch)
    assert out.shape == (B,)
    assert torch.isfinite(out).all()
    assert (out >= 0).all()


def test_regret_baseline_parallel_matches_sequential():
    """The joblib per-dataset parallel path (B >= 8) gives identical scores to
    the sequential path — each fit stays single-threaded, so results don't change."""
    # B must stay >= _min_parallel_batch (8) to exercise the parallel branch;
    # T/train_n are shrunk since the equivalence assertion doesn't depend on
    # dataset size (histgbr's OOF cross_val_predict makes each fit k× more
    # expensive, audit F18, and this test fits it twice — seq and par).
    batch = _reg_batch(B=8, T=24, H=3, train_n=16)
    kw = dict(num_quantiles=99, num_ref_quantiles=49, backend="histgbr")
    seq = RegretBaseline(CRPSLoss(99), n_jobs=1, **kw)(batch)
    par = RegretBaseline(CRPSLoss(99), n_jobs=2, **kw)(batch)
    assert torch.allclose(seq, par)


def test_floor_path_marks_invalid():
    """F7: a constant-target dataset is unscorable, not a near-perfect reference."""
    import torch

    from tabzz.losses.registry import make_loss
    from tabzz.priors.baselines import RegretBaseline
    from tests.helpers import RegressionMockPrior

    loss_fn = make_loss("crps", num_quantiles=999)
    rb = RegretBaseline(loss_fn, num_ref_quantiles=49, backend="histgbr", n_jobs=1)
    b = RegressionMockPrior(batch_size=2).sample(2, generator=torch.Generator().manual_seed(0))
    b.y[0] = 0.0
    rb(b)
    assert rb.last_valid.tolist() == [False, True]


def test_interp_extrap_extends_tails_linearly():
    import numpy as np

    from tabzz.priors.baselines.regret import interp_extrap

    alphas = np.array([0.1, 0.5, 0.9])
    q = np.array([-1.0, 0.0, 1.0])
    out = interp_extrap(np.array([0.05, 0.5, 0.95]), alphas, q)
    assert np.allclose(out, [-1.125, 0.0, 1.125])


def test_default_ref_quantiles_is_199():
    from tabzz.losses.registry import make_loss
    from tabzz.priors.baselines import RegretBaseline

    rb = RegretBaseline(make_loss("crps", num_quantiles=999), backend="histgbr")
    assert rb.num_ref_quantiles == 199


@pytest.mark.skipif(not _HAS_CATBOOST, reason="catboost not installed")
def test_catboost_reference_defaults_to_gaussian_uncertainty():
    """MultiQuantile with 199 levels costs minutes per fit; the default is one
    RMSEWithUncertainty fit (mean + per-row variance -> Gaussian quantiles)."""
    rb = RegretBaseline(CRPSLoss(num_quantiles=99), num_quantiles=99)
    assert rb.catboost_loss == "uncertainty"
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 3))
    y = X[:, 0] + np.where(X[:, 1] > 0, 2.0, 0.2) * rng.normal(size=300)
    q = rb._predict_quantiles(X, y, np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]))
    assert q.shape == (2, 99) and np.all(np.diff(q, axis=1) >= 0)
    spread = q[:, 89] - q[:, 9]
    assert spread[0] > 3 * spread[1]  # heteroscedastic: noisy region is wider


def test_catboost_loss_validated():
    with pytest.raises(ValueError, match="catboost_loss"):
        RegretBaseline(CRPSLoss(num_quantiles=99), num_quantiles=99, catboost_loss="bogus")
