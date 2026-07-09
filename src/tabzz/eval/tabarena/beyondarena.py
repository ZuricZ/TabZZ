"""BeyondArena regression source — vendored metadata + HF data + IID splits.

BeyondArena's task list and per-dataset metadata (target, task type, size, split
rules) are a bundled CSV (vendored here as ``data/beyondarena_regression.csv``),
so this source needs no ``tabarena`` runtime dependency. Raw tables are loaded
from the HF dataset ``TabArena/BeyondArena`` by dataset name.

Scope (this file): **IID (``task_type='random'``) regression datasets**, with a
size cap so the in-context model sees all/most of the data (no starvation
confound). Splits are reconstructed by KFold — leak-safe for IID (established for
the OpenML source). **Temporal/grouped** datasets carry `time_on`/`group_on`
rules and must use those native splits (a random split would leak); they are
excluded here and are the follow-up.
"""

import csv
from pathlib import Path

import numpy as np

from tabzz.eval.tabarena.loader import Split, TaskData, TaskSpec

_META_PATH = Path(__file__).parent / "data" / "beyondarena_regression.csv"
_HF_REPO = "TabArena/BeyondArena"


def load_metadata() -> list[dict]:
    """Read the vendored BeyondArena regression metadata rows."""
    with open(_META_PATH, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class BeyondArenaSource:
    """:class:`TabArenaSource` over BeyondArena IID regression datasets.

    Args:
        max_instances: Keep only datasets with ``num_instances <= this`` so the
            FM's context covers the data (unstarved). None keeps all.
        iid_only: Keep only ``task_type == 'random'`` (IID). Temporal/grouped need
            their native protocol and are excluded here.
        n_repeats: KFold repeats for the reconstructed IID splits.
        n_folds: KFold folds (test ≈ 1/n_folds).
        val_frac: Fraction of each fold's train carved as validation.
    """

    def __init__(
        self,
        max_instances: int | None = 10000,
        iid_only: bool = True,
        n_repeats: int = 3,
        n_folds: int = 3,
        val_frac: float = 0.2,
    ) -> None:
        self.n_repeats = n_repeats
        self.n_folds = n_folds
        self.val_frac = val_frac
        self._meta: dict[int, dict] = {}
        self._specs: list[TaskSpec] = []
        self._nrows: dict[int, int] = {}
        for i, r in enumerate(load_metadata()):
            if iid_only and r.get("task_type") != "random":
                continue
            n = int(float(r["num_instances"]))
            if max_instances is not None and n > max_instances:
                continue
            self._meta[i] = r
            self._specs.append(
                TaskSpec(
                    task_id=i,
                    name=r["dataset_name"],
                    n_rows=n,
                    n_features=int(float(r["num_features"])),
                )
            )

    def list_regression_tasks(self) -> list[TaskSpec]:
        """Return the (filtered) BeyondArena IID regression tasks."""
        return list(self._specs)

    def load_task(self, task_id: int) -> TaskData:
        """Load one dataset's raw table from HF; target from the metadata."""
        from datasets import load_dataset

        r = self._meta[task_id]
        df = load_dataset(_HF_REPO, r["dataset_name"], split="train").to_pandas()
        target = r["target_name"]
        y = df[target].to_numpy(dtype=float)
        X_df = df.drop(columns=[target])
        cat_mask = np.array(
            [str(dt) in ("object", "category", "bool") for dt in X_df.dtypes], dtype=bool
        )
        self._nrows[task_id] = len(y)
        return TaskData(task_id=task_id, X=X_df.to_numpy(), y=y, categorical_mask=cat_mask)

    def load_splits(self, task_id: int) -> list[Split]:
        """Leak-safe reconstructed IID KFold splits (valid for random tasks)."""
        from sklearn.model_selection import KFold

        n = self._nrows.get(task_id) or int(float(self._meta[task_id]["num_instances"]))
        idx = np.arange(n)
        splits: list[Split] = []
        for repeat in range(self.n_repeats):
            kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=repeat)
            for fold, (tr_all, te) in enumerate(kf.split(idx)):
                rng = np.random.default_rng(repeat * 1000 + fold)
                perm = rng.permutation(tr_all)
                n_val = int(len(perm) * self.val_frac)
                splits.append(
                    Split(
                        repeat=repeat,
                        fold=fold,
                        train_idx=np.sort(perm[n_val:]),
                        val_idx=np.sort(perm[:n_val]),
                        test_idx=np.sort(te),
                        split_type="iid",
                    )
                )
        return splits
