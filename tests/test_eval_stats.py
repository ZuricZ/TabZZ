import numpy as np
import pandas as pd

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
    assert abs(r.mde80 - 2.8 * r.se_task) < 1e-12


def test_detects_large_effect():
    a, b = _frames(task_effect_sd=0.001, delta=-0.05)
    r = paired_task_level(a, b)
    assert r.t < -5 and r.ci95[1] < 0 and r.frac_tasks_favoring_a == 1.0


def test_seed_column_averaged_and_sd_reported():
    a, b = _frames()
    a2 = pd.concat([a.assign(seed=0), a.assign(seed=1, crps=a.crps + 0.01)])
    r = paired_task_level(a2, b)
    assert r.n_splits == 21 and r.seed_sd > 0
