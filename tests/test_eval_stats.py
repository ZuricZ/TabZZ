import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from tabzz.eval.stats import paired_task_level


def _frames(task_effect_sd=0.05, n_tasks=7, folds=3, delta=0.0, seed=0):
    rng = np.random.default_rng(seed)
    rows_a, rows_b = [], []
    for t in range(n_tasks):
        eff = rng.normal(0, task_effect_sd)
        for f in range(folds):
            base = 0.5 + rng.normal(0, 0.01)
            rows_a.append(dict(task_id=t, repeat=0, fold=f, crps=base + delta + eff))
            rows_b.append(dict(task_id=t, repeat=0, fold=f, crps=base))
    return pd.DataFrame(rows_a), pd.DataFrame(rows_b)


def test_task_level_se_exceeds_split_se_with_task_effects():
    a, b = _frames()
    r = paired_task_level(a, b)
    assert r.se_task > r.se_split
    assert r.n_tasks == 7 and r.n_splits == 21
    # mde80 = (t_975 + t_80) * se_task
    t_975 = stats.t.ppf(0.975, df=r.df)
    t_80 = stats.t.ppf(0.8, df=r.df)
    expected_mde = (t_975 + t_80) * r.se_task
    assert abs(r.mde80 - expected_mde) < 1e-12


def test_detects_large_effect():
    a, b = _frames(task_effect_sd=0.001, delta=-0.05)
    r = paired_task_level(a, b)
    assert r.t < -5 and r.ci95[1] < 0 and r.frac_tasks_favoring_a == 1.0


def test_seed_column_averaged_and_sd_reported():
    a, b = _frames()
    a2 = pd.concat([a.assign(seed=0), a.assign(seed=1, crps=a.crps + 0.01)])
    r = paired_task_level(a2, b)
    assert r.n_splits == 21 and r.seed_sd > 0


def test_ci95_is_t_interval():
    """ci95 should equal mean ± t_{0.975,df} * se_task."""
    a, b = _frames(n_tasks=10, folds=2)
    r = paired_task_level(a, b)
    t_975 = stats.t.ppf(0.975, df=r.df)
    expected_lo = r.mean - t_975 * r.se_task
    expected_hi = r.mean + t_975 * r.se_task
    assert abs(r.ci95[0] - expected_lo) < 1e-12
    assert abs(r.ci95[1] - expected_hi) < 1e-12


def test_bootstrap_ci_different_from_t_interval():
    """ci95_boot is the percentile bootstrap, which differs from t-interval."""
    a, b = _frames(n_tasks=7, folds=3)
    r = paired_task_level(a, b)
    assert r.ci95 != r.ci95_boot  # Different intervals


def test_log_ratio_on_known_values():
    """Test log_ratio=True computes log(a/b) instead of a - b."""
    rows_a = [
        dict(task_id=0, repeat=0, fold=0, crps=2.0),
        dict(task_id=1, repeat=0, fold=0, crps=3.0),
    ]
    rows_b = [
        dict(task_id=0, repeat=0, fold=0, crps=1.0),
        dict(task_id=1, repeat=0, fold=0, crps=1.0),
    ]
    a, b = pd.DataFrame(rows_a), pd.DataFrame(rows_b)
    r = paired_task_level(a, b, log_ratio=True, n_boot=100)
    # Per-task: log(2/1) = 0.693, log(3/1) = 1.099; mean = 0.896
    expected = (np.log(2.0) + np.log(3.0)) / 2
    assert abs(r.mean - expected) < 1e-12


def test_unequal_folds_per_task():
    """Tasks with different numbers of folds should be weighted equally."""
    rows_a, rows_b = [], []
    # Task 0: 2 folds
    for f in range(2):
        rows_a.append(dict(task_id=0, repeat=0, fold=f, crps=0.6))
        rows_b.append(dict(task_id=0, repeat=0, fold=f, crps=0.5))
    # Task 1: 4 folds
    for f in range(4):
        rows_a.append(dict(task_id=1, repeat=0, fold=f, crps=0.8))
        rows_b.append(dict(task_id=1, repeat=0, fold=f, crps=0.5))
    a, b = pd.DataFrame(rows_a), pd.DataFrame(rows_b)
    r = paired_task_level(a, b, n_boot=100)
    # Per-task means: (0.6-0.5, 0.8-0.5) = (0.1, 0.3)
    expected_mean = (0.1 + 0.3) / 2
    assert abs(r.mean - expected_mean) < 1e-12
    assert r.n_tasks == 2


def test_bootstrap_determinism():
    """Same seed should give identical ci95_boot."""
    a, b = _frames(n_tasks=5, folds=2, seed=42)
    r1 = paired_task_level(a, b, n_boot=500, seed=99)
    r2 = paired_task_level(a, b, n_boot=500, seed=99)
    assert r1.ci95_boot == r2.ci95_boot


def test_identical_arms_t_zero_no_warning():
    """When arms are identical, t should be 0.0 with no RuntimeWarning."""
    # Create truly identical arms
    rows = [dict(task_id=t, repeat=0, fold=f, crps=0.5) for t in range(7) for f in range(3)]
    a = pd.DataFrame(rows)
    b = pd.DataFrame(rows)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = paired_task_level(a, b)
    # Filter to only RuntimeWarning
    runtime_warns = [x for x in w if issubclass(x.category, RuntimeWarning)]
    assert len(runtime_warns) == 0
    assert r.t == 0.0


def test_key_sets_differ():
    """Raises ValueError when key sets differ after seed-average."""
    rows_a = [
        dict(task_id=0, repeat=0, fold=0, crps=0.5),
        dict(task_id=1, repeat=0, fold=0, crps=0.5),
    ]
    rows_b = [dict(task_id=0, repeat=0, fold=0, crps=0.5)]
    a, b = pd.DataFrame(rows_a), pd.DataFrame(rows_b)
    with pytest.raises(ValueError, match="unmatched"):
        paired_task_level(a, b)


def test_duplicate_keys_after_seed_average():
    """Raises ValueError when duplicate keys remain after seed-average."""
    rows_a = [
        dict(task_id=0, repeat=0, fold=0, crps=0.5),
        dict(task_id=0, repeat=0, fold=0, crps=0.6),
        dict(task_id=1, repeat=0, fold=0, crps=0.5),
    ]
    rows_b = [
        dict(task_id=0, repeat=0, fold=0, crps=0.5),
        dict(task_id=1, repeat=0, fold=0, crps=0.5),
    ]
    a, b = pd.DataFrame(rows_a), pd.DataFrame(rows_b)
    with pytest.raises(ValueError, match="Duplicate keys remain"):
        paired_task_level(a, b)


def test_nan_in_value():
    """Raises ValueError when value column contains NaN."""
    rows_a = [dict(task_id=0, repeat=0, fold=0, crps=np.nan)]
    a = pd.DataFrame(rows_a)
    b = pd.DataFrame([dict(task_id=0, repeat=0, fold=0, crps=0.5)])
    with pytest.raises(ValueError, match="NaN"):
        paired_task_level(a, b)


def test_log_ratio_with_nonpositive():
    """Raises ValueError when log_ratio=True and value <= 0."""
    rows_a = [dict(task_id=0, repeat=0, fold=0, crps=0.0)]
    a = pd.DataFrame(rows_a)
    b = pd.DataFrame([dict(task_id=0, repeat=0, fold=0, crps=0.5)])
    with pytest.raises(ValueError, match="log_ratio"):
        paired_task_level(a, b, log_ratio=True)


def test_p_value_two_sided():
    """p_value should match the two-sided t-test."""
    a, b = _frames(n_tasks=10, folds=2)
    r = paired_task_level(a, b)
    # p_value = P(|t| >= |observed t|)
    expected_p = 2 * (1 - stats.t.cdf(abs(r.t), df=r.df))
    assert abs(r.p_value - expected_p) < 1e-10


def test_seed_sd_only_from_splits_with_multiple_seeds():
    """seed_sd averages only over splits with >= 2 seeds, pooled across arms."""
    rows_a = [
        dict(task_id=0, repeat=0, fold=0, seed=0, crps=0.5),
        dict(task_id=0, repeat=0, fold=0, seed=1, crps=0.51),
        dict(task_id=0, repeat=0, fold=1, seed=0, crps=0.52),  # fold=1 has only 1 seed
        dict(task_id=1, repeat=0, fold=0, seed=0, crps=0.5),
        dict(task_id=1, repeat=0, fold=0, seed=1, crps=0.51),
        dict(task_id=1, repeat=0, fold=1, seed=0, crps=0.52),
    ]
    rows_b = [
        dict(task_id=0, repeat=0, fold=0, seed=0, crps=0.5),
        dict(task_id=0, repeat=0, fold=0, seed=1, crps=0.50),
        dict(task_id=0, repeat=0, fold=1, seed=0, crps=0.50),
        dict(task_id=1, repeat=0, fold=0, seed=0, crps=0.5),
        dict(task_id=1, repeat=0, fold=0, seed=1, crps=0.50),
        dict(task_id=1, repeat=0, fold=1, seed=0, crps=0.50),
    ]
    a, b = pd.DataFrame(rows_a), pd.DataFrame(rows_b)
    r = paired_task_level(a, b)
    # Only folds with >=2 seeds are counted: fold=0 in both tasks
    # SD across seeds in a at (t=0, fold=0): std([0.5, 0.51]) ≈ 0.00707
    # SD across seeds in b at (t=0, fold=0): std([0.5, 0.50]) = 0.0
    # SD across seeds in a at (t=1, fold=0): std([0.5, 0.51]) ≈ 0.00707
    # SD across seeds in b at (t=1, fold=0): std([0.5, 0.50]) = 0.0
    # Average should be nonzero
    assert r.seed_sd > 0


def test_wilcoxon_p_matches_scipy_on_per_task_diffs():
    a, b = _frames(task_effect_sd=0.02, n_tasks=10, delta=-0.01, seed=3)
    r = paired_task_level(a, b)
    per_task = (
        a.groupby("task_id")["crps"].mean() - b.groupby("task_id")["crps"].mean()
    ).to_numpy()
    assert r.wilcoxon_p == pytest.approx(stats.wilcoxon(per_task).pvalue)


def test_holm_adjustment():
    from tabzz.eval.stats import holm

    adj = holm([0.019, 0.793, 0.942, 0.819, 0.758])
    assert adj[0] == pytest.approx(0.095)
    assert adj[1:] == [1.0, 1.0, 1.0, 1.0]
    # Monotone: a larger raw p never gets a smaller adjusted p.
    assert holm([0.024, 0.040, 0.034]) == pytest.approx([0.072, 0.072, 0.072])
    assert holm([]) == []
