"""TabArena data access and task selection.

This module is the single point of contact with the external benchmark and the
only place that imports ``tabarena``. Everything downstream consumes the plain
dataclasses defined here (:class:`TaskSpec`, :class:`Split`, :class:`TaskData`)
through the :class:`TabArenaSource` protocol, so the rest of the harness never
learns whether the data came from the live TabArena package or the OpenML
fallback.

It also owns the fixed dev/held-out task partition (persisted to
``partition.json``): splitting the *tasks* into a development pool and a held-out
pool keeps method-level hyperparameters from being tuned on the tasks that are
reported.

All external imports are guarded, so this module (and the whole harness) imports
and tests without ``tabarena`` or ``openml`` installed.
"""

import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

_PARTITION_PATH = Path(__file__).with_name("partition.json")


@dataclass(frozen=True)
class TaskSpec:
    """Metadata for one TabArena regression task.

    Attributes:
        task_id: OpenML/TabArena task id.
        name: Human-readable dataset name.
        n_rows: Total row count.
        n_features: Feature count (before preprocessing).
        pool: "dev" (method development) or "held_out" (final reporting).
    """

    task_id: int
    name: str
    n_rows: int
    n_features: int
    pool: str = "dev"


@dataclass(frozen=True)
class Split:
    """One predefined train/validation/test split for a task.

    Row indices are positional into the task's design matrix. ``val_idx`` may be
    empty for sources that do not carve an inner validation set.

    Attributes:
        repeat: CV repeat index.
        fold: CV fold index.
        train_idx: Row indices of the training partition.
        val_idx: Row indices of the validation partition (may be length 0).
        test_idx: Row indices of the test partition.
    """

    repeat: int
    fold: int
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray


@dataclass(frozen=True)
class TaskData:
    """Materialized design matrix and target for one task.

    Attributes:
        task_id: Task id this data belongs to.
        X: Feature matrix of shape (n_rows, n_features); numeric columns are
            float, categorical columns may be object dtype.
        y: Continuous regression target of shape (n_rows,).
        categorical_mask: Boolean mask of shape (n_features,); True marks a
            categorical column.
    """

    task_id: int
    X: np.ndarray
    y: np.ndarray
    categorical_mask: np.ndarray


@runtime_checkable
class TabArenaSource(Protocol):
    """Abstract source of TabArena regression tasks, data, and splits.

    Implementations isolate whatever external dependency actually serves the
    data. The harness depends only on this protocol, so tests inject a fake.
    """

    def list_regression_tasks(self) -> list[TaskSpec]:
        """Return all regression tasks (pool field is a placeholder here)."""
        ...

    def load_task(self, task_id: int) -> TaskData:
        """Return the materialized design matrix and target for a task."""
        ...

    def load_splits(self, task_id: int) -> list[Split]:
        """Return the task's predefined train/validation/test splits."""
        ...


def default_source() -> TabArenaSource:
    """Return the best available live source.

    Prefers the TabArena package (official splits). Falls back to reconstructing
    the CV protocol from OpenML if TabArena is not importable — this yields the
    same *datasets* but regenerated (non-official) splits, so it is for
    development/offline use, not leaderboard-exact reporting.

    Returns:
        A concrete :class:`TabArenaSource`.

    Raises:
        ImportError: If neither ``tabarena`` nor ``openml`` is installed.
    """
    try:
        import tabarena  # noqa: F401

        return _TabArenaPackageSource()
    except Exception:
        pass
    try:
        import openml  # noqa: F401

        warnings.warn(
            "tabarena not importable — using the OpenML fallback: same datasets "
            "but REGENERATED (non-official) splits. Fine for development; install "
            'the [bench] extra (pip install -e ".[bench]") for leaderboard-exact '
            "splits before reporting final numbers.",
            stacklevel=2,
        )
        return _OpenMLSource()
    except Exception as e:
        raise ImportError(
            "TabArena eval needs the optional [bench] extra: "
            'pip install -e ".[bench]" (installs tabarena; openml is the fallback).'
        ) from e


class _TabArenaPackageSource:
    """Live source backed by the ``tabarena`` package (guarded import)."""

    def list_regression_tasks(self) -> list[TaskSpec]:
        from tabarena import TabArenaContext  # type: ignore

        ctx = TabArenaContext()
        specs: list[TaskSpec] = []
        for meta in ctx.task_metadata:
            if str(getattr(meta, "problem_type", "")).lower() not in {"regression", "reg"}:
                continue
            specs.append(
                TaskSpec(
                    task_id=int(meta.task_id),
                    name=str(getattr(meta, "name", meta.task_id)),
                    n_rows=int(getattr(meta, "n_rows", 0)),
                    n_features=int(getattr(meta, "n_features", 0)),
                )
            )
        return specs

    def load_task(self, task_id: int) -> TaskData:
        from tabarena import TabArenaContext  # type: ignore

        ctx = TabArenaContext()
        X_df, y = ctx.load_task_data(task_id)
        cat_mask = np.array([str(dt) in ("object", "category") for dt in X_df.dtypes], dtype=bool)
        return TaskData(
            task_id=task_id,
            X=X_df.to_numpy(),
            y=np.asarray(y, dtype=float),
            categorical_mask=cat_mask,
        )

    def load_splits(self, task_id: int) -> list[Split]:
        from tabarena import TabArenaContext  # type: ignore

        ctx = TabArenaContext()
        splits: list[Split] = []
        for repeat, fold, tr, va, te in ctx.iter_splits(task_id):
            splits.append(
                Split(
                    repeat=int(repeat),
                    fold=int(fold),
                    train_idx=np.asarray(tr, dtype=int),
                    val_idx=np.asarray(va, dtype=int),
                    test_idx=np.asarray(te, dtype=int),
                )
            )
        return splits


class _OpenMLSource:
    """Fallback source: reproduce the 10x3 CV protocol from OpenML directly."""

    def __init__(self, n_repeats: int = 10, n_folds: int = 3, val_frac: float = 0.2) -> None:
        self.n_repeats = n_repeats
        self.n_folds = n_folds
        self.val_frac = val_frac

    def list_regression_tasks(self) -> list[TaskSpec]:
        part = load_partition()
        return [
            TaskSpec(task_id=tid, name=str(tid), n_rows=0, n_features=0, pool=pool)
            for pool, ids in part.items()
            for tid in ids
        ]

    def load_task(self, task_id: int) -> TaskData:
        import openml

        task = openml.tasks.get_task(task_id)
        dataset = task.get_dataset()
        X_df, y, categorical, _ = dataset.get_data(target=dataset.default_target_attribute)
        return TaskData(
            task_id=task_id,
            X=X_df.to_numpy(),
            y=np.asarray(y, dtype=float),
            categorical_mask=np.asarray(categorical, dtype=bool),
        )

    def load_splits(self, task_id: int) -> list[Split]:
        from sklearn.model_selection import KFold

        n = self.load_task(task_id).X.shape[0]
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
                    )
                )
        return splits


# --- Fixed dev / held-out task partition ------------------------------------


def load_partition() -> dict[str, list[int]]:
    """Load the checked-in dev/held-out task partition.

    Returns:
        Dict ``{"dev": [task_id, ...], "held_out": [task_id, ...]}``.

    Raises:
        FileNotFoundError: If ``partition.json`` is missing.
        ValueError: If the two pools overlap.
    """
    with open(_PARTITION_PATH) as f:
        part = json.load(f)
    part = {"dev": list(map(int, part["dev"])), "held_out": list(map(int, part["held_out"]))}
    overlap = set(part["dev"]) & set(part["held_out"])
    if overlap:
        raise ValueError(f"dev and held_out pools overlap: {sorted(overlap)}")
    return part


def build_partition(
    task_ids: list[int], held_out_frac: float = 0.4, seed: int = 0
) -> dict[str, list[int]]:
    """Partition task ids into dev/held-out pools deterministically.

    Args:
        task_ids: All regression task ids to partition.
        held_out_frac: Fraction of tasks reserved for final reporting.
        seed: RNG seed for the shuffle (fixed → reproducible partition).

    Returns:
        Dict ``{"dev": [...], "held_out": [...]}`` with disjoint, sorted pools.
    """
    ids = np.array(sorted(set(int(t) for t in task_ids)))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ids))
    n_held = int(round(len(ids) * held_out_frac))
    held = sorted(int(t) for t in ids[perm[:n_held]])
    dev = sorted(int(t) for t in ids[perm[n_held:]])
    return {"dev": dev, "held_out": held}


def save_partition(partition: dict[str, list[int]]) -> None:
    """Write a dev/held-out partition to ``partition.json``.

    Args:
        partition: Dict with "dev" and "held_out" task-id lists.

    Raises:
        ValueError: If the two pools overlap.
    """
    overlap = set(partition["dev"]) & set(partition["held_out"])
    if overlap:
        raise ValueError(f"dev and held_out pools overlap: {sorted(overlap)}")
    with open(_PARTITION_PATH, "w") as f:
        json.dump(
            {"dev": sorted(partition["dev"]), "held_out": sorted(partition["held_out"])},
            f,
            indent=2,
        )
