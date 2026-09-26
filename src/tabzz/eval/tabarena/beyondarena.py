"""BeyondArena regression source — vendored metadata + HF data + native splits.

BeyondArena's task list and per-dataset metadata (target, task type, size, split
rules) are a bundled CSV (vendored here as ``data/beyondarena_regression.csv``),
so this source needs no ``tabarena`` runtime dependency. Raw tables are loaded
from the HF dataset ``TabArena/BeyondArena`` by dataset name.

Splits, per ``task_type`` — all **leak-safe by construction** (asserted at
generation), using the split-key columns present in the HF table:

* ``random`` (IID): KFold.
* ``grouped``: GroupKFold on ``group_on`` — no group in both train and test.
* ``temporal``: expanding time-ordered windows on ``time_on`` —
  ``max(time[train]) <= min(time[test])``, no lookahead.

The split-key column (``group_on`` / ``time_on``) is dropped from the features —
it's an identifier / the ordering key, not a predictor. These reconstructed
splits are leak-safe and honor each dataset's protocol, but are not byte-
identical to BeyondArena's official folds.
"""

import csv
import importlib.util
from pathlib import Path

import numpy as np

from tabzz.eval.tabarena.loader import Split, TaskData, TaskSpec

_META_PATH = Path(__file__).parent / "data" / "beyondarena_regression.csv"
_HF_REPO = "TabArena/BeyondArena"
# Hub parquet + fastparquet is the default: it is fast (HF ``datasets`` took minutes per
# table on a Linux box) and is the path G1 was validated on. HF ``datasets`` is only the
# fallback when fastparquet is missing (it needs pyarrow, which crashes after torch on Windows).
_USE_HF_DATASETS = importlib.util.find_spec("fastparquet") is None


# Dropped from the "all" test pool: same data as a task we train or validate on.
EVAL_EXCLUDE = {
    "mercedes_benz_greener_manufacturing": "same data as an OpenML-335 validation task",
}


def load_metadata() -> list[dict]:
    """Read the vendored BeyondArena regression metadata rows."""
    with open(_META_PATH, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _load_table(dataset_name: str):
    """Load one BeyondArena dataset as a DataFrame.

    Downloads the dataset's ``dataset.parquet`` files from the hub and reads
    them with pandas (fastparquet), concatenated in sorted path order. Falls
    back to HF ``datasets`` when fastparquet is not installed.

    Args:
        dataset_name: The HF config / folder name.

    Returns:
        pandas.DataFrame with every column of the raw table.
    """
    import pandas as pd

    if _USE_HF_DATASETS:
        from datasets import load_dataset

        return load_dataset(_HF_REPO, dataset_name, split="train").to_pandas()

    import huggingface_hub

    root = huggingface_hub.snapshot_download(
        repo_id=_HF_REPO, repo_type="dataset", allow_patterns=[f"{dataset_name}/*/dataset.parquet"]
    )
    files = sorted((Path(root) / dataset_name).rglob("dataset.parquet"))
    if not files:
        raise FileNotFoundError(f"no dataset.parquet for {dataset_name!r} in {_HF_REPO}")
    df = pd.concat([pd.read_parquet(f, engine="fastparquet") for f in files], ignore_index=True)
    # fastparquet returns dictionary-encoded columns as `category`; HF datasets returns plain
    # values. Match it, or numeric columns get ordinal-encoded instead of standardized.
    for col in df.columns:
        if isinstance(df[col].dtype, pd.CategoricalDtype):
            cats = df[col].cat.categories
            df[col] = df[col].astype(cats.dtype if pd.api.types.is_numeric_dtype(cats) else object)
    return df


class BeyondArenaSource:
    """:class:`TabArenaSource` over BeyondArena regression datasets.

    Args:
        max_instances: Keep only datasets with ``num_instances <= this`` so the
            FM's context covers the data (unstarved). None keeps all.
        task_types: Which task types to include — subset of
            ``{"random", "grouped", "temporal"}``. Default IID only.
        n_folds: Number of folds (test ≈ 1/n_folds per fold; expanding windows
            for temporal).
        val_frac: Fraction of each fold's train carved as validation (group- /
            time-clean).
    """

    def __init__(
        self,
        max_instances: int | None = 10000,
        task_types: tuple[str, ...] = ("random",),
        n_folds: int = 3,
        val_frac: float = 0.2,
    ) -> None:
        self.task_types = set(task_types)
        self.n_folds = n_folds
        self.val_frac = val_frac
        self._meta: dict[int, dict] = {}
        self._specs: list[TaskSpec] = []
        self._nrows: dict[int, int] = {}
        self._splitkey: dict[int, np.ndarray] = {}
        for i, r in enumerate(load_metadata()):
            if r.get("task_type") not in self.task_types:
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
        """Return the (filtered) BeyondArena regression tasks."""
        return list(self._specs)

    def load_task(self, task_id: int) -> TaskData:
        """Load one dataset's raw table from HF; cache the split key; drop it."""
        import pandas as pd

        r = self._meta[task_id]
        df = _load_table(r["dataset_name"])
        target = r["target_name"]
        y = df[target].to_numpy(dtype=float)

        drop = [target]
        tt = r["task_type"]
        if tt == "grouped":
            col = r["group_on"]
            # Groups as strings with an NA sentinel — robust to None/missing ids.
            self._splitkey[task_id] = pd.Series(df[col]).fillna("__NA__").astype(str).to_numpy()
            drop.append(col)
        elif tt == "temporal":
            col = r["time_on"]
            tv = df[col]
            if tv.dtype == object:
                tv = pd.to_datetime(tv, errors="coerce")
            # Store a numeric rank (NaN/NaT last) so ordering + comparisons are
            # always type-safe regardless of the time column's dtype.
            self._splitkey[task_id] = (
                pd.Series(tv).rank(method="first", na_option="bottom").to_numpy()
            )
            drop.append(col)

        X_df = df.drop(columns=[c for c in drop if c in df.columns])
        cat_mask = np.array(
            [str(dt) in ("object", "category", "bool") for dt in X_df.dtypes], dtype=bool
        )
        self._nrows[task_id] = len(y)
        return TaskData(
            task_id=task_id,
            X=X_df.to_numpy(),
            y=y,
            categorical_mask=cat_mask,
            feature_names=[str(c) for c in X_df.columns],
        )

    def load_splits(self, task_id: int) -> list[Split]:
        """Native leak-safe splits dispatched on task_type."""
        tt = self._meta[task_id]["task_type"]
        if tt == "grouped":
            return self._grouped_splits(task_id)
        if tt == "temporal":
            return self._temporal_splits(task_id)
        return self._iid_splits(task_id)

    def _iid_splits(self, task_id: int) -> list[Split]:
        from sklearn.model_selection import KFold

        n = self._nrows.get(task_id) or int(float(self._meta[task_id]["num_instances"]))
        idx = np.arange(n)
        splits: list[Split] = []
        for repeat in range(self.n_folds):
            kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=repeat)
            for fold, (tr_all, te) in enumerate(kf.split(idx)):
                rng = np.random.default_rng(repeat * 1000 + fold)
                perm = rng.permutation(tr_all)
                n_val = int(len(perm) * self.val_frac)
                splits.append(
                    Split(
                        repeat,
                        fold,
                        np.sort(perm[n_val:]),
                        np.sort(perm[:n_val]),
                        np.sort(te),
                        split_type="iid",
                    )
                )
        return splits

    def _grouped_splits(self, task_id: int) -> list[Split]:
        from sklearn.model_selection import GroupKFold, GroupShuffleSplit

        groups = self._splitkey[task_id]
        idx = np.arange(len(groups))
        splits: list[Split] = []
        for fold, (tr_all, te) in enumerate(
            GroupKFold(n_splits=self.n_folds).split(idx, groups=groups)
        ):
            gss = GroupShuffleSplit(n_splits=1, test_size=self.val_frac, random_state=fold)
            sub, va = next(gss.split(tr_all, groups=groups[tr_all]))
            train, val = tr_all[sub], tr_all[va]
            g_tr, g_va, g_te = set(groups[train]), set(groups[val]), set(groups[te])
            assert g_tr.isdisjoint(g_te) and g_va.isdisjoint(g_te) and g_tr.isdisjoint(g_va), (
                f"GROUP LEAK in {self._meta[task_id]['dataset_name']} fold {fold}"
            )
            splits.append(
                Split(0, fold, np.sort(train), np.sort(val), np.sort(te), split_type="grouped")
            )
        return splits

    def _temporal_splits(self, task_id: int) -> list[Split]:
        times = self._splitkey[task_id]
        order = np.argsort(times, kind="stable")  # ascending time
        blocks = np.array_split(order, self.n_folds + 1)  # time-ordered blocks
        splits: list[Split] = []
        for fold in range(self.n_folds):
            train_val = np.concatenate(blocks[: fold + 1])  # earliest blocks (time-ordered)
            test = blocks[fold + 1]  # the next block in time (all after train_val)
            n_val = int(len(train_val) * self.val_frac)
            val = train_val[len(train_val) - n_val :]  # latest slice of train (still < test)
            train = train_val[: len(train_val) - n_val]
            name = self._meta[task_id]["dataset_name"]
            assert times[train].max() <= times[test].min(), f"TIME LEAK (train≥test) in {name}"
            if len(val):
                assert times[train].max() <= times[val].min(), f"TIME LEAK (train≥val) in {name}"
                assert times[val].max() <= times[test].min(), f"TIME LEAK (val≥test) in {name}"
            splits.append(
                Split(0, fold, np.sort(train), np.sort(val), np.sort(test), split_type="temporal")
            )
        return splits
