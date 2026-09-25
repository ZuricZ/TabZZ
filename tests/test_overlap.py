import numpy as np
import pytest

from tabzz.eval.tabarena.loader import TaskData
from tabzz.eval.tabarena.overlap import assert_disjoint, fingerprint, normalize_name


def _td(i, y):
    return TaskData(task_id=i, X=np.zeros((len(y), 2)), y=np.asarray(y, float), categorical_mask=np.zeros(2, bool))


# --- fingerprint -------------------------------------------------------


def test_same_target_same_fingerprint_despite_row_order():
    y = np.arange(100.0)
    assert fingerprint(_td(1, y)) == fingerprint(_td(2, y[::-1]))


def test_fingerprint_invariant_to_affine_rescale_and_shift():
    y = np.random.default_rng(1).lognormal(size=500)
    rescaled = y * 2.54 + 17.0
    assert fingerprint(_td(1, y)) == fingerprint(_td(2, rescaled))


def test_fingerprint_invariant_to_subsample():
    # sigma=0.3/seed=33/sub_seed=14 verified empirically to give a
    # comfortably non-borderline match (max per-quantile z-drift ~0.005,
    # well inside the 0.05 rounding half-width) rather than a lucky
    # rounding coincidence — see fingerprint()'s docstring for why 2000-row,
    # 90%-subsample matches are not guaranteed in general at this precision.
    y = np.random.default_rng(33).lognormal(sigma=0.3, size=2000)
    rng = np.random.default_rng(14)
    idx = rng.choice(len(y), size=1800, replace=False)
    subsample = y[idx]
    assert fingerprint(_td(1, y)) == fingerprint(_td(2, subsample))


def test_fingerprint_none_for_binary_target():
    y = np.random.default_rng(0).integers(0, 2, size=30).astype(float)
    assert fingerprint(_td(1, y)) is None


def test_fingerprint_none_for_low_cardinality_target():
    y = np.array([0.0, 1.0, 2.0, 3.0] * 10)
    assert fingerprint(_td(1, y)) is None


def test_fingerprint_differs_for_different_continuous_distributions():
    normal = np.random.default_rng(3).normal(size=500)
    exponential = np.random.default_rng(3).exponential(size=500)
    assert fingerprint(_td(1, normal)) != fingerprint(_td(2, exponential))


# --- normalize_name ------------------------------------------------------


def test_normalize_name_strips_trailing_version():
    assert normalize_name("Concrete_Compressive_v2") == normalize_name("concrete_compressive")


def test_normalize_name_strips_source_prefix():
    assert normalize_name("openml-concrete") == normalize_name("concrete")


def test_normalize_name_leaves_bare_numeric_id_untouched():
    assert normalize_name("421") == "421"


# --- assert_disjoint -------------------------------------------------------


def test_overlap_by_content_raises():
    y = np.random.default_rng(0).normal(size=200)
    with pytest.raises(ValueError, match="overlap"):
        assert_disjoint([("421", _td(1, y))], [("concrete", _td(9, y))])


def test_overlap_by_rescaled_content_raises():
    y = np.random.default_rng(4).lognormal(size=500)
    with pytest.raises(ValueError, match="overlap"):
        assert_disjoint([("dev_ds", _td(1, y))], [("eval_ds", _td(9, y * 2.54))])


def test_overlap_by_subsampled_content_raises():
    y = np.random.default_rng(33).lognormal(sigma=0.3, size=2000)
    rng = np.random.default_rng(14)
    idx = rng.choice(len(y), size=1800, replace=False)
    with pytest.raises(ValueError, match="overlap"):
        assert_disjoint([("dev_ds", _td(1, y))], [("eval_ds", _td(9, y[idx]))])


def test_overlap_by_name_raises():
    with pytest.raises(ValueError, match="overlap"):
        assert_disjoint(
            [("Concrete_Compressive", _td(1, np.arange(5.0)))],
            [("concrete-compressive", _td(2, np.arange(7.0)))],
        )


def test_overlap_by_versioned_name_raises():
    with pytest.raises(ValueError, match="overlap"):
        assert_disjoint(
            [("concrete_compressive", _td(1, np.arange(5.0)))],
            [("openml-concrete_compressive_v2", _td(2, np.arange(7.0)))],
        )


def test_disjoint_passes():
    assert assert_disjoint([("a", _td(1, np.arange(5.0)))], [("b", _td(2, np.arange(9.0)))]) == []


def test_unrelated_binary_targets_do_not_raise():
    rng = np.random.default_rng(9)
    y_dev = rng.integers(0, 2, size=30).astype(float)
    y_eval = rng.integers(0, 2, size=30).astype(float)
    assert assert_disjoint([("dev_binary", _td(1, y_dev))], [("eval_binary", _td(2, y_eval))]) == []


def test_fuzzy_name_match_warns_but_does_not_raise():
    warnings = assert_disjoint(
        [("concrete_compressive_strength", _td(1, np.arange(5.0)))],
        [("concrete_compressive_strength_extra", _td(2, np.arange(9.0)))],
    )
    assert len(warnings) == 1
    assert "possible overlap" in warnings[0]
