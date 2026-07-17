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
