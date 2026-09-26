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
