import numpy as np
import pytest

from tabzz.eval.tabarena.loader import TaskData
from tabzz.eval.tabarena.overlap import (
    assert_disjoint,
    coarse_fingerprint,
    fingerprint,
    normalize_name,
)


def _td(i, y):
    return TaskData(
        task_id=i,
        X=np.zeros((len(y), 2)),
        y=np.asarray(y, float),
        categorical_mask=np.zeros(2, bool),
    )


# --- fingerprint (strict) --------------------------------------------------


def test_same_target_same_fingerprint_despite_row_order():
    y = np.arange(100.0)
    assert fingerprint(_td(1, y)) == fingerprint(_td(2, y[::-1]))


def test_fingerprint_invariant_to_affine_rescale_and_shift():
    y = np.random.default_rng(1).lognormal(size=500)
    rescaled = y * 2.54 + 17.0
    assert fingerprint(_td(1, y)) == fingerprint(_td(2, rescaled))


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


def test_fingerprint_not_invariant_to_subsample_by_design():
    # Strict is deliberately narrow: a subsampled duplicate has a different n,
    # so it must never strict-match (that's the coarse tier's job instead).
    y = np.random.default_rng(2).lognormal(size=2000)
    rng = np.random.default_rng(1000)
    idx = rng.choice(len(y), size=1800, replace=False)
    assert fingerprint(_td(1, y)) != fingerprint(_td(2, y[idx]))


# --- coarse_fingerprint -----------------------------------------------------


def test_coarse_fingerprint_none_for_binary_target():
    y = np.random.default_rng(0).integers(0, 2, size=30).astype(float)
    assert coarse_fingerprint(_td(1, y)) is None


def test_coarse_overlap_warns_over_subsample_seeds_statistically():
    # Statistical, not cherry-picked: over 20 fresh seeds, a fixed-scheme 90%
    # subsample of a 2000-row lognormal target should trigger a coarse-content
    # overlap warning in at least 18/20 cases. assert_disjoint's coarse check
    # is a numeric tolerance on the raw (unrounded) coarse quantiles rather
    # than exact equality of coarse_fingerprint's rounded string — see
    # assert_disjoint's docstring for why exact-string matching at any fixed
    # rounding can't hit this recall without destroying the tier's ability to
    # tell unrelated datasets apart.
    matches = 0
    for seed in range(20):
        y = np.random.default_rng(seed).lognormal(size=2000)
        rng = np.random.default_rng(seed + 1000)
        idx = rng.choice(len(y), size=1800, replace=False)
        warnings = assert_disjoint([("dev_ds", _td(1, y))], [("eval_ds", _td(2, y[idx]))])
        if any("coarse-content" in w for w in warnings):
            matches += 1
    assert matches >= 18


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
        assert_disjoint([("dev_ds", _td(1, y))], [("eval_ds", _td(9, y * 2.54 + 17.0))])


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


def test_renamed_subsampled_duplicate_does_not_raise_but_warns_coarse():
    y = np.random.default_rng(2).lognormal(size=2000)
    rng = np.random.default_rng(1000)
    idx = rng.choice(len(y), size=1800, replace=False)
    warnings = assert_disjoint(
        [("dev_original_name", _td(1, y))],
        [("eval_completely_different_name", _td(2, y[idx]))],
    )
    assert any("coarse-content" in w for w in warnings)


def test_unrelated_normal_targets_do_not_raise():
    y_dev = np.random.default_rng(11).normal(size=500)
    y_eval = np.random.default_rng(22).normal(size=700)
    # Must not raise; a coarse warning (content looks similar) is acceptable.
    assert_disjoint([("dev_alpha", _td(1, y_dev))], [("eval_beta", _td(2, y_eval))])


def test_disjoint_passes():
    dev = [("a", _td(1, np.arange(5.0)))]
    ev = [("zzzzzzzzz", _td(2, np.arange(1000.0)))]
    assert assert_disjoint(dev, ev) == []


def test_unrelated_binary_targets_do_not_raise():
    rng = np.random.default_rng(9)
    y_dev = rng.integers(0, 2, size=30).astype(float)
    y_eval = rng.integers(0, 2, size=30).astype(float)
    dev = [("dev_binary_alpha", _td(1, y_dev))]
    ev = [("eval_binary_beta", _td(2, y_eval))]
    assert assert_disjoint(dev, ev) == []


def test_fuzzy_name_match_warns_but_does_not_raise():
    warnings = assert_disjoint(
        [("concrete_compressive_strength", _td(1, np.arange(5.0)))],
        [("concrete_compressive_strength_extra", _td(2, np.arange(9.0)))],
    )
    assert any("fuzzy-name" in w for w in warnings)


def _named(y, cols, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(len(y), len(cols)))
    return TaskData(0, X, np.asarray(y, float), np.zeros(len(cols), bool), feature_names=list(cols))


_INSURANCE = ["age", "sex", "bmi", "children", "smoker", "region"]


def test_matching_column_names_raise_even_when_target_differs():
    """A re-upload with a rescaled/rounded target evades the target fingerprint; columns do not."""
    rng = np.random.default_rng(0)
    dev = [("medical_cost", _named(rng.normal(size=1338), _INSURANCE))]
    ev = [("healthcare_insurance_expenses", _named(rng.gamma(2.0, size=1338), _INSURANCE, 1))]
    with pytest.raises(ValueError, match="columns"):
        assert_disjoint(dev, ev)


def test_partial_column_overlap_warns():
    rng = np.random.default_rng(1)
    dev = [("a", _named(rng.normal(size=500), ["age", "bmi", "smoker", "income", "zip", "tenure"]))]
    ev = [("b", _named(rng.gamma(2.0, size=500), ["age", "bmi", "smoker", "income", "debt"], 1))]
    warns = assert_disjoint(dev, ev)
    assert any("[columns]" in w for w in warns)


def test_generic_column_names_are_not_evidence():
    rng = np.random.default_rng(2)
    cols = [f"x{i}" for i in range(8)]
    dev = [("kin8nm", _named(rng.normal(size=800), cols))]
    ev = [("other", _named(rng.gamma(2.0, size=800), cols, 1))]
    assert not any("[columns]" in w for w in assert_disjoint(dev, ev))


def test_missing_feature_names_skip_the_column_check():
    rng = np.random.default_rng(3)
    dev = [("a", TaskData(0, rng.normal(size=(50, 3)), rng.normal(size=50), np.zeros(3, bool)))]
    ev = [("b", TaskData(0, rng.normal(size=(50, 3)), rng.gamma(2.0, size=50), np.zeros(3, bool)))]
    assert all("[columns]" not in w for w in assert_disjoint(dev, ev))
