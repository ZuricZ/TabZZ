"""Prior that streams real regression datasets as SyntheticBatches.

Lets the D1 tilt / TrainingScheme post-train on real data (the dev task pool)
instead of the synthetic TabICL prior. Satisfies the Prior seam, so TiltedPrior
and the training schemes consume it unchanged. Each batch fixes a common row
count T (datasets with fewer rows are skipped) and zero-pads features to the
batch-max width H, emitting the per-dataset active-feature count d — the layout
TabICLModel expects (col_feature_group=False).
"""

import numpy as np
import torch

from tabzz.eval.tabarena.pipeline import preprocess_split
from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.interfaces.prior import Prior


class RealDataPrior(Prior):
    """Sample real datasets from a task pool as regression SyntheticBatches.

    Args:
        source: A TabArenaSource (list_regression_tasks / load_task).
        task_ids: Task ids to draw from (the dev pool — never held-out).
        total_rows: Rows per dataset in the batch (T); datasets with fewer usable
            rows are skipped when drawn.
        train_frac: Fraction of the T rows used as in-context train rows.
        device: Torch device string.
        min_rows: Minimum raw rows a task must have to be eligible.
        batch_size: Default number of datasets per batch. Read by
            the unified training scheme (which expects the prior to expose ``batch_size``);
            ``sample`` still honors its explicit ``batch_size`` argument.
    """

    def __init__(
        self,
        source,
        task_ids: list[int],
        *,
        total_rows: int = 256,
        train_frac: float = 0.7,
        device: str = "cpu",
        min_rows: int = 32,
        batch_size: int = 4,
    ) -> None:
        self.source = source
        self.task_ids = list(task_ids)
        self.total_rows = total_rows
        self.train_frac = train_frac
        self.device = device
        self.min_rows = max(min_rows, total_rows)
        self.batch_size = batch_size
        self._cache: dict[int, object] = {}
        self._eligible: list[int] | None = None

    def _load(self, task_id: int):
        if task_id not in self._cache:
            self._cache[task_id] = self.source.load_task(task_id)
        return self._cache[task_id]

    def _one(self, task_id: int, generator: torch.Generator) -> tuple[np.ndarray, np.ndarray, int]:
        """Return (X_num[T, d], y_std[T], d) for one drawn dataset."""
        data = self._load(task_id)
        n = data.X.shape[0]
        perm = torch.randperm(n, generator=generator).numpy()[: self.total_rows]
        n_train = max(2, int(round(self.total_rows * self.train_frac)))
        # Preprocess only the drawn rows: stats come from the train rows and apply row-wise,
        # so this equals transforming the whole table (up to 1M rows) and then indexing.
        X_num, y_std, _ = preprocess_split(
            data.X[perm], data.y[perm], data.categorical_mask, np.arange(n_train)
        )
        return X_num, y_std, X_num.shape[1]

    def sample(self, batch_size: int, *, generator: torch.Generator) -> SyntheticBatch:
        """Sample a batch of real datasets (see class docstring)."""
        if self._eligible is None:
            self._eligible = [
                t for t in self.task_ids if self._load(t).X.shape[0] >= self.min_rows
            ]
        eligible = self._eligible
        if not eligible:
            raise ValueError("No eligible tasks meet min_rows for RealDataPrior.")
        pick = [
            eligible[int(torch.randint(len(eligible), (1,), generator=generator).item())]
            for _ in range(batch_size)
        ]
        rows = [self._one(t, generator) for t in pick]
        H = max(d for _, _, d in rows)
        T = self.total_rows
        n_train = max(2, int(round(T * self.train_frac)))
        X = torch.zeros((batch_size, T, H), dtype=torch.float32, device=self.device)
        y = torch.zeros((batch_size, T), dtype=torch.float32, device=self.device)
        d = torch.zeros(batch_size, dtype=torch.long, device=self.device)
        for i, (xi, yi, di) in enumerate(rows):
            X[i, :, :di] = torch.as_tensor(xi, dtype=torch.float32, device=self.device)
            y[i] = torch.as_tensor(yi, dtype=torch.float32, device=self.device)
            d[i] = di
        return SyntheticBatch(
            X=X,
            y=y,
            d=d,
            seq_lens=torch.full((batch_size,), T, dtype=torch.long, device=self.device),
            train_sizes=torch.full((batch_size,), n_train, dtype=torch.long, device=self.device),
            task="regression",
        )
