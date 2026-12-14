"""Tests for the paired arm comparison."""

import pandas as pd
import pytest

from experiments.paper1.compare_arms import compare


def _csv(tmp_path, name, seed, offset):
    rows = [
        dict(task_id=t, repeat=0, fold=f, crps=0.3 + 0.01 * t + offset)
        for t in range(6)
        for f in range(3)
    ]
    p = tmp_path / f"{name}_s{seed}.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


def test_compare_detects_constant_shift(tmp_path):
    a = [_csv(tmp_path, "a", s, -0.002) for s in range(3)]
    b = [_csv(tmp_path, "b", s, 0.0) for s in range(3)]
    r = compare(a, b)
    assert r["diff"] == pytest.approx(-0.002, abs=1e-9)
    assert r["n_seeds"] == 3
    assert r["frac_tasks_favoring_a"] == 1.0


def test_compare_rejects_mismatched_seed_counts(tmp_path):
    with pytest.raises(ValueError, match="seed"):
        compare([_csv(tmp_path, "a", 0, 0.0)], [])


def test_compare_excludes_tasks(tmp_path):
    a = [_csv(tmp_path, "a", s, -0.002) for s in range(2)]
    b = [_csv(tmp_path, "b", s, 0.0) for s in range(2)]
    assert compare(a, b)["n_tasks"] == 6
    r = compare(a, b, exclude_tasks=[0, 5])
    assert r["n_tasks"] == 4
    assert r["diff"] == pytest.approx(-0.002, abs=1e-9)
