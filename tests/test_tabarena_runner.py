import numpy as np
import pytest
from scipy.stats import norm

from tabzz.eval.tabarena import evaluate_task, run_tabarena
from tabzz.eval.tabarena.loader import Split, TaskData, TaskSpec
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
            rng = np.random.default_rng(fold)
            perm = rng.permutation(idx)
            te = np.sort(perm[:15])
            va = np.sort(perm[15:25])
            tr = np.sort(perm[25:])
            splits.append(Split(0, fold, tr, va, te))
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


def test_evaluate_task_records():
    source = FakeSource([_make_task(1)])
    recs = evaluate_task(
        TaskSpec(1, "1", 0, 0), source, GaussianPredictor(), _reference(), num_quantiles=NUM_Q
    )
    assert len(recs) == 2  # two folds
    for r in recs:
        assert np.isfinite(r.crps) and np.isfinite(r.ref_crps)
        assert r.crossing_rate == 0.0  # Gaussian quantiles are sorted
        assert r.regret == pytest.approx(r.crps - r.ref_crps)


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
    tasks = [_make_task(1, seed=1), _make_task(2, seed=2)]
    source = FakeSource(tasks)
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
    # opt-in succeeds.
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
