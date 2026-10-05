import csv

import numpy as np
import pytest
from scipy.stats import norm

from tabzz.eval.tabarena import (
    evaluate_task,
    format_summary,
    run_tabarena,
    summarize,
    to_csv,
)
from tabzz.eval.tabarena.loader import Split, TaskData, TaskSpec
from tabzz.eval.tabarena.runner import RunResult, SplitRecord
from tabzz.losses.crps import CRPSLoss
from tabzz.priors.baselines import RegretBaseline

NUM_Q = 21


def _make_task(task_id, n=60, p=4, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    w = rng.normal(size=p)
    y = (X @ w + 0.1 * rng.normal(size=n)).astype(np.float32)
    return TaskData(task_id=task_id, X=X, y=y, categorical_mask=np.zeros(p, dtype=bool))


class FakeSource:
    def __init__(self, tasks):
        self._tasks = {t.task_id: t for t in tasks}

    def list_regression_tasks(self):
        return [TaskSpec(tid, str(tid), 0, 0) for tid in self._tasks]

    def load_task(self, task_id):
        return self._tasks[task_id]

    def load_splits(self, task_id):
        n = self._tasks[task_id].X.shape[0]
        idx = np.arange(n)
        splits = []
        for fold in range(2):
            perm = np.random.default_rng(fold).permutation(idx)
            splits.append(
                Split(0, fold, np.sort(perm[25:]), np.sort(perm[15:25]), np.sort(perm[:15]))
            )
        return splits


class GaussianPredictor:
    def __init__(self, num_quantiles=NUM_Q):
        self.tau = np.linspace(0.0, 1.0, num_quantiles + 2)[1:-1]

    def predict(self, X_num, y_std, split, test_batch):
        ytr = y_std[split.train_idx]
        mu, sd = float(ytr.mean()), max(float(ytr.std()), 1e-6)
        row = mu + sd * norm.ppf(self.tau)
        return np.tile(row, (len(split.test_idx), 1)).astype(np.float32)


def _reference():
    return RegretBaseline(CRPSLoss(num_quantiles=NUM_Q), num_quantiles=NUM_Q, backend="histgbr")


# --- runner ------------------------------------------------------------------


def test_evaluate_task_records():
    source = FakeSource([_make_task(1)])
    recs = evaluate_task(
        TaskSpec(1, "1", 0, 0), source, GaussianPredictor(), _reference(), num_quantiles=NUM_Q
    )
    assert len(recs) == 2
    for r in recs:
        assert np.isfinite(r.crps) and np.isfinite(r.ref_score)
        assert r.crossing_rate == 0.0
        assert r.metric == "crps"  # reference default
        assert r.regret == pytest.approx(r.crps - r.ref_score)
        # set sizes recorded and non-overlapping-consistent
        assert r.n_train > 0 and r.n_test > 0


def test_evaluate_task_records_seed_defaults_to_zero():
    """M8: records get a seed column so per-seed CSVs can be concatenated and
    averaged by paired_task_level; default is 0 when no seed is passed."""
    source = FakeSource([_make_task(1)])
    recs = evaluate_task(
        TaskSpec(1, "1", 0, 0), source, GaussianPredictor(), _reference(), num_quantiles=NUM_Q
    )
    assert all(r.seed == 0 for r in recs)


def test_evaluate_task_records_seed_is_recorded():
    source = FakeSource([_make_task(1)])
    recs = evaluate_task(
        TaskSpec(1, "1", 0, 0),
        source,
        GaussianPredictor(),
        _reference(),
        num_quantiles=NUM_Q,
        seed=7,
    )
    assert all(r.seed == 7 for r in recs)


def test_run_tabarena_propagates_seed_to_records():
    source = FakeSource([_make_task(1, seed=1)])
    specs = [TaskSpec(1, "1", 0, 0, "dev")]
    result = run_tabarena(
        source, specs, GaussianPredictor(), _reference(), pool="dev", num_quantiles=NUM_Q, seed=3
    )
    assert result.records and all(r.seed == 3 for r in result.records)


def test_splits_per_task_cap():
    source = FakeSource([_make_task(1)])
    recs = evaluate_task(
        TaskSpec(1, "1", 0, 0),
        source,
        GaussianPredictor(),
        _reference(),
        num_quantiles=NUM_Q,
        splits_per_task=1,
    )
    assert len(recs) == 1


def test_run_dev_pool_aggregates():
    source = FakeSource([_make_task(1, seed=1), _make_task(2, seed=2)])
    specs = [TaskSpec(1, "1", 0, 0, "dev"), TaskSpec(2, "2", 0, 0, "dev")]
    result = run_tabarena(
        source, specs, GaussianPredictor(), _reference(), pool="dev", num_quantiles=NUM_Q
    )
    assert len(result.records) == 4
    assert {r.task_id for r in result.records} == {1, 2}


def test_held_out_guard():
    source = FakeSource([_make_task(1)])
    specs = [TaskSpec(1, "1", 0, 0, "held_out")]
    with pytest.raises(PermissionError):
        run_tabarena(source, specs, GaussianPredictor(), _reference(), pool="held_out")
    result = run_tabarena(
        source,
        specs,
        GaussianPredictor(),
        _reference(),
        pool="held_out",
        allow_held_out=True,
        num_quantiles=NUM_Q,
    )
    assert len(result.records) == 2


# --- reporting ---------------------------------------------------------------


def _rec(task_id, fold, n_test, crps, regret):
    return SplitRecord(
        task_id=task_id,
        repeat=0,
        fold=fold,
        split_type="iid",
        n_train=40,
        n_val=10,
        n_test=n_test,
        metric="crps",
        crps=crps,
        rmse=crps + 0.2,
        ref_score=crps - regret,
        regret=regret,
        crossing_rate=0.0,
    )


def _result():
    recs = [_rec(1, 0, 10, 0.5, -0.1), _rec(1, 1, 10, 0.8, 0.2), _rec(2, 0, 20, 0.4, -0.1)]
    return RunResult(pool="dev", mode="in_context", records=recs)


def test_summarize():
    s = summarize(_result())
    assert s["n_splits"] == 3 and s["n_tasks"] == 2
    assert abs(s["mean_crps"] - (0.5 + 0.8 + 0.4) / 3) < 1e-9
    assert abs(s["tilted_frac"] - 1 / 3) < 1e-9
    assert abs(s["win_rate_vs_ref"] - 2 / 3) < 1e-9


def test_summarize_empty():
    assert summarize(RunResult(pool="dev", mode="in_context")) == {"n_splits": 0, "n_tasks": 0}


def test_to_csv(tmp_path):
    path = tmp_path / "out.csv"
    to_csv(_result(), str(path))
    with open(path) as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3 and rows[0]["task_id"] == "1"


def test_to_csv_includes_seed_column(tmp_path):
    """M8: the CSV carries a seed column (0 when the run had no seed)."""
    path = tmp_path / "out.csv"
    to_csv(_result(), str(path))
    with open(path) as f:
        rows = list(csv.DictReader(f))
    assert all(row["seed"] == "0" for row in rows)


def test_format_summary_string():
    text = format_summary(_result())
    assert "TabArena regression" in text and "mean_crps" in text


def test_summarize_reports_set_sizes():
    s = summarize(_result())
    assert s["mean_n_train"] == 40 and s["mean_n_test"] == pytest.approx((10 + 10 + 20) / 3)
    assert s["total_test_rows"] == 40


def test_leakage_guard_raises_on_overlap():
    from tabzz.eval.tabarena.loader import Split
    from tabzz.eval.tabarena.runner import _assert_no_leakage

    ok = Split(0, 0, np.array([0, 1, 2]), np.array([3]), np.array([4, 5]))
    _assert_no_leakage(ok)  # disjoint -> fine
    leak = Split(0, 0, np.array([0, 1, 2]), np.array([3]), np.array([2, 5]))  # 2 in train & test
    with pytest.raises(AssertionError, match="LEAKAGE"):
        _assert_no_leakage(leak)
