"""Regression training-corpus selection from an OpenML task listing (offline)."""

import pandas as pd

from tabzz.eval.tabarena.corpus import OpenMLTaskListSource, select_candidates


def _row(tid, did, name, n=2000, d=10, status="active", target="y", proc="10-fold Crossvalidation"):
    return dict(tid=tid, did=did, name=name, status=status, target_feature=target,
                estimation_procedure=proc, NumberOfInstances=n, NumberOfFeatures=d + 1)


def _listing():
    return pd.DataFrame([
        _row(1, 10, "kin8nm"),
        _row(2, 10, "kin8nm", proc="33% Holdout set"),  # second task on same dataset
        _row(3, 11, "kin8nm", n=3000),                   # second upload, same name
        _row(4, 12, "tiny", n=100),                      # too few rows
        _row(5, 13, "huge", n=5_000_000),                # too many rows
        _row(6, 14, "wide", d=500),                      # too many features
        _row(7, 15, "old", status="deactivated"),
        _row(8, 16, "BNG(cpu_act)"),                     # synthetic generator
        _row(9, 17, "fri_c1_1000_10"),                   # synthetic generator
        _row(10, 18, "Concrete_Compressive_v2"),         # excluded by name (val/test)
        _row(11, 19, "notarget", target=None),
        _row(12, 20, "airfoil_self_noise"),
        _row(13, 21, "targetonly", d=0),              # no features
    ])


def test_select_candidates_filters_and_dedupes():
    out = select_candidates(_listing(), exclude_names=["openml-concrete-compressive"])
    assert list(out["name"]) == ["airfoil_self_noise", "kin8nm"]
    kin = out.set_index("name").loc["kin8nm"]
    assert (kin["tid"], kin["did"]) == (1, 10)  # first upload, CV task preferred


def test_select_candidates_bounds_are_configurable():
    out = select_candidates(_listing(), exclude_names=[], min_rows=50, max_rows=10_000_000,
                            max_features=1000)
    assert {"tiny", "huge", "wide"} <= set(out["name"])


def test_task_list_source_lists_given_tasks():
    src = OpenMLTaskListSource([5, 3])
    assert [s.task_id for s in src.list_regression_tasks()] == [3, 5]


import numpy as np

from tabzz.eval.tabarena.corpus import find_duplicates, screen_flags, screen_stats
from tabzz.eval.tabarena.loader import TaskData


def _task(y, X=None, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(len(y), 4)) if X is None else X
    mask = np.zeros(X.shape[1], bool)
    return TaskData(task_id=0, X=X, y=np.asarray(y, dtype=float), categorical_mask=mask)


def test_screen_flags_deterministic_linear_target_as_too_easy():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 4))
    s = screen_stats(_task(X @ np.array([1.0, -2.0, 0.5, 3.0]), X))
    assert s["lin_r2"] > 0.99
    assert "too_easy" in screen_flags(s, min_rows=1000)


def test_screen_flags_classification_in_disguise_and_small():
    y = np.random.default_rng(1).integers(0, 3, size=1500)
    flags = screen_flags(screen_stats(_task(y)), min_rows=10_000)
    assert "few_unique_y" in flags and "small" in flags


def test_screen_flags_pass_a_learnable_nonlinear_task():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(3000, 4))
    y = np.sin(2 * X[:, 0]) + X[:, 1] ** 2 + 0.3 * rng.normal(size=3000)
    s = screen_stats(_task(y, X))
    assert s["gbdt_r2"] > s["lin_r2"] + 0.1
    assert screen_flags(s, min_rows=1000) == []


def test_find_duplicates_groups_identical_and_rescaled_targets():
    rng = np.random.default_rng(3)
    y = rng.normal(size=2000)
    tasks = {"a": _task(y), "b": _task(3 * y + 7), "c": _task(rng.normal(size=2000))}
    assert find_duplicates(tasks) == {"b": "a"}
