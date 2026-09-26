import numpy as np
import torch

from tabzz.eval.tabarena.loader import TaskData, TaskSpec
from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.priors.real_data_prior import RealDataPrior


class _FakeSource:
    """Two synthetic regression tasks with different feature counts."""

    def __init__(self):
        rng = np.random.default_rng(0)
        self._data = {
            10: TaskData(
                10,
                rng.normal(size=(400, 3)).astype("float32"),
                rng.normal(size=400).astype("float32"),
                np.zeros(3, bool),
            ),
            11: TaskData(
                11,
                rng.normal(size=(400, 5)).astype("float32"),
                rng.normal(size=400).astype("float32"),
                np.zeros(5, bool),
            ),
        }

    def list_regression_tasks(self):
        return [
            TaskSpec(task_id=t, name=str(t), n_rows=400, n_features=d.X.shape[1])
            for t, d in self._data.items()
        ]

    def load_task(self, task_id):
        return self._data[task_id]


def test_sample_shapes_and_padding():
    prior = RealDataPrior(_FakeSource(), task_ids=[10, 11], total_rows=64, train_frac=0.75)
    g = torch.Generator().manual_seed(0)
    batch = prior.sample(4, generator=g)
    assert isinstance(batch, SyntheticBatch)
    assert batch.task == "regression"
    assert batch.X.shape == (4, 64, 5)  # H padded to max feature count
    assert batch.y.shape == (4, 64)
    assert batch.seq_lens.tolist() == [64, 64, 64, 64]
    assert batch.train_sizes.tolist() == [48, 48, 48, 48]  # round(64 * 0.75)
    assert set(batch.d.tolist()) <= {3, 5}  # per-dataset active feature count
    # padded feature columns beyond d[i] are exactly zero
    for i in range(4):
        di = int(batch.d[i].item())
        assert torch.count_nonzero(batch.X[i, :, di:]) == 0


def test_sample_is_deterministic_given_generator():
    prior = RealDataPrior(_FakeSource(), task_ids=[10, 11], total_rows=64)
    b1 = prior.sample(4, generator=torch.Generator().manual_seed(7))
    b2 = prior.sample(4, generator=torch.Generator().manual_seed(7))
    assert torch.equal(b1.X, b2.X) and torch.equal(b1.d, b2.d)


def test_one_preprocesses_only_the_drawn_rows_bit_identically():
    """Preprocessing only the T drawn rows equals full-table preprocessing then indexing.

    Stats are fit on the train rows and applied row-wise, so the other rows of a large
    table (1M-row OpenML tasks) never matter; transforming them made steps ~20 s.
    """
    from tabzz.eval.tabarena.pipeline import preprocess_split

    rng = np.random.default_rng(1)
    n = 3000
    X = np.empty((n, 3), dtype=object)
    X[:, 0] = rng.normal(size=n)
    X[:, 1] = rng.choice(["a", "b", "c", None], size=n)
    X[:, 2] = np.where(rng.random(n) < 0.1, np.nan, rng.normal(size=n))
    y = rng.normal(size=n)
    data = TaskData(7, X, y, np.array([False, True, False]))

    class _Src:
        def load_task(self, task_id):
            return data

    prior = RealDataPrior(_Src(), task_ids=[7], total_rows=128, train_frac=0.7)
    got_X, got_y, d = prior._one(7, torch.Generator().manual_seed(3))

    perm = torch.randperm(n, generator=torch.Generator().manual_seed(3)).numpy()[:128]
    n_train = int(round(128 * 0.7))
    ref_X, ref_y, _ = preprocess_split(X, y, data.categorical_mask, perm[:n_train])
    assert d == 3
    np.testing.assert_array_equal(got_X, ref_X[perm])
    np.testing.assert_array_equal(got_y, ref_y[perm])


def test_parallel_preprocessing_is_bit_identical_to_serial():
    """n_workers only moves the per-dataset preprocessing off the main process."""
    serial = RealDataPrior(_FakeSource(), task_ids=[10, 11], total_rows=64, n_workers=0)
    parallel = RealDataPrior(_FakeSource(), task_ids=[10, 11], total_rows=64, n_workers=2)
    ga, gb = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
    for _ in range(2):
        a, b = serial.sample(4, generator=ga), parallel.sample(4, generator=gb)
        assert torch.equal(a.X, b.X) and torch.equal(a.y, b.y) and torch.equal(a.d, b.d)
    assert torch.equal(ga.get_state(), gb.get_state())
    parallel.close()


def test_fast_draw_picks_distinct_rows_deterministically():
    """fast_draw samples T distinct rows directly instead of shuffling the whole table."""
    p = RealDataPrior(_FakeSource(), task_ids=[10], total_rows=64, fast_draw=True)
    a = p._draw(10, torch.Generator().manual_seed(1))[0]
    b = p._draw(10, torch.Generator().manual_seed(1))[0]
    c = p._draw(10, torch.Generator().manual_seed(2))[0]
    assert a.shape == (64, 3) and np.array_equal(a, b) and not np.array_equal(a, c)
    assert len({tuple(r) for r in a}) == 64
    slow = RealDataPrior(_FakeSource(), task_ids=[10], total_rows=64)
    assert not np.array_equal(a, slow._draw(10, torch.Generator().manual_seed(1))[0])


def test_rows_with_missing_targets_are_dropped_on_load():
    """Some OpenML corpus datasets have NaN targets; TabICL fails on a NaN in y."""
    rng = np.random.default_rng(4)
    y = rng.normal(size=400).astype("float32")
    y[::5] = np.nan

    class _Src:
        def load_task(self, task_id):
            X = rng.normal(size=(400, 3)).astype("float32")
            return TaskData(task_id, X, y, np.zeros(3, bool))

    prior = RealDataPrior(_Src(), task_ids=[1], total_rows=64)
    batch = prior.sample(2, generator=torch.Generator().manual_seed(0))
    assert torch.isfinite(batch.y).all()
    assert prior._load(1).X.shape[0] == 320
