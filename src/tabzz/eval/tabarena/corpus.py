"""A larger real-data regression training corpus drawn from OpenML.

G2 showed that continued training on the 10-task OpenML-335 dev pool specializes the
released model to those tasks. This module selects a broad pool of OpenML regression
tasks for training, excluding the validation and test datasets by name here and by
content fingerprint later (``experiments/corpus/build_regression_corpus.py --verify``).
"""

import numpy as np
import pandas as pd

from tabzz.eval.tabarena.loader import TaskData, TaskSpec, _OpenMLSource
from tabzz.eval.tabarena.overlap import fingerprint, normalize_name

# OpenML hosts large synthetic generators among its regression tasks; they are not real data.
_SYNTHETIC_PREFIXES = ("bng(", "fri_c", "friedman", "synthetic")


def select_candidates(
    tasks: pd.DataFrame,
    *,
    exclude_names: list[str],
    min_rows: int = 500,
    max_rows: int = 200_000,
    max_features: int = 100,
    min_features: int = 1,
) -> pd.DataFrame:
    """Filter an OpenML regression task listing down to one task per real dataset.

    Args:
        tasks: ``openml.tasks.list_tasks(task_type=SUPERVISED_REGRESSION,
            output_format="dataframe")``.
        exclude_names: Dataset names that must not be trained on (validation and test
            pools); matched after :func:`normalize_name`.
        min_rows: Minimum instances (a batch draws up to ``max_seq_len`` rows).
        max_rows: Maximum instances (keeps downloads and caches manageable).
        max_features: Maximum features, target excluded.
        min_features: Minimum features, target excluded.

    Returns:
        Rows of ``tasks`` sorted by name: active, with a target, within the size bounds,
        not synthetic, not excluded; one task per dataset (10-fold CV preferred, then
        lowest task id) and one dataset per normalized name (lowest dataset id).
    """
    t = tasks.copy()
    n_feat = t["NumberOfFeatures"].astype(float) - 1
    n_rows = t["NumberOfInstances"].astype(float)
    lower = t["name"].str.lower()
    keep = (
        (t["status"] == "active")
        & t["target_feature"].notna()
        & n_rows.between(min_rows, max_rows)
        & n_feat.between(min_features, max_features)
        & ~lower.str.startswith(_SYNTHETIC_PREFIXES)
    )
    t = t[keep].copy()
    t["_norm"] = t["name"].map(normalize_name)
    t = t[~t["_norm"].isin({normalize_name(n) for n in exclude_names})]
    t["_cv"] = ~t["estimation_procedure"].astype(str).str.contains("10-fold")
    t = t.sort_values(["did", "_cv", "tid"]).drop_duplicates("did")
    t = t.sort_values("did").drop_duplicates("_norm")
    return t.drop(columns=["_norm", "_cv"]).sort_values("name", key=lambda s: s.str.lower())


class OpenMLTaskListSource(_OpenMLSource):
    """OpenML source over an explicit task-id list instead of a benchmark suite.

    Args:
        task_ids: OpenML regression task ids.
    """

    def __init__(self, task_ids: list[int]) -> None:
        super().__init__()
        self.task_ids = sorted(int(t) for t in task_ids)

    def list_regression_tasks(self) -> list[TaskSpec]:
        """The given tasks (sizes filled in on load)."""
        return [TaskSpec(task_id=t, name=str(t), n_rows=0, n_features=0) for t in self.task_ids]


def screen_stats(data: TaskData, *, max_rows: int = 5000, seed: int = 0) -> dict[str, float]:
    """Quality statistics for one candidate training dataset.

    Mirrors the curation logic of Grinsztajn et al.'s suite and Real-TabPFN: size, a
    target that is genuinely continuous, and a task that is neither trivially linear
    nor pure noise. R^2 values are 3-fold cross-validated on a random subsample of at
    most ``max_rows`` rows, after the same preprocessing training uses.

    Args:
        data: The dataset.
        max_rows: Rows used for the R^2 fits.
        seed: Subsample and CV seed.

    Returns:
        Dict with n_rows, n_features, cells, n_unique_y, top_frac (share of the most
        common target value), missing_frac (share of missing feature cells), lin_r2
        (ridge) and gbdt_r2 (HistGradientBoosting).
    """
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold, cross_val_score

    from tabzz.eval.tabarena.pipeline import preprocess_split

    y = np.asarray(data.y, dtype=float)
    X = data.X
    n, d = X.shape
    finite = np.isfinite(y)
    _, counts = np.unique(y[finite], return_counts=True)
    missing = pd.isna(pd.DataFrame(X)).to_numpy().mean() if d else 1.0
    stats = {
        "n_rows": float(n),
        "n_features": float(d),
        "cells": float(n * d),
        "n_unique_y": float(len(counts)),
        "top_frac": float(counts.max() / finite.sum()) if len(counts) else 1.0,
        "missing_frac": float(missing),
        "lin_r2": float("nan"),
        "gbdt_r2": float("nan"),
    }
    idx = np.flatnonzero(finite)
    if len(idx) < 30 or len(counts) < 2 or d == 0:
        return stats
    rng = np.random.default_rng(seed)
    idx = rng.permutation(idx)[:max_rows]
    Xs, ys, _ = preprocess_split(X[idx], y[idx], data.categorical_mask, np.arange(len(idx)))
    cv = KFold(3, shuffle=True, random_state=seed)
    stats["lin_r2"] = float(cross_val_score(RidgeCV(), Xs, ys, cv=cv, scoring="r2").mean())
    gbdt = HistGradientBoostingRegressor(max_iter=200, random_state=seed)
    stats["gbdt_r2"] = float(cross_val_score(gbdt, Xs, ys, cv=cv, scoring="r2").mean())
    return stats


def screen_flags(
    stats: dict[str, float],
    *,
    min_rows: int = 10_000,
    min_unique_y: int = 20,
    max_top_frac: float = 0.5,
    max_missing_frac: float = 0.5,
    easy_r2: float = 0.99,
    min_gbdt_r2: float = 0.05,
) -> list[str]:
    """Reasons to drop a candidate (empty list = keep).

    Args:
        stats: Output of :func:`screen_stats`.
        min_rows: Real-TabPFN keeps only datasets larger than every eval dataset
            (their cut is 10k rows; our BeyondArena eval pool is capped at 10k too).
        min_unique_y: Fewer distinct targets suggests classification or ordinal data.
        max_top_frac: A single target value covering more than this share.
        max_missing_frac: Share of missing feature cells.
        easy_r2: Linear R^2 at or above this means a (near-)deterministic linear task.
        min_gbdt_r2: GBDT R^2 below this means no learnable signal.

    Returns:
        Flag names among small, few_unique_y, dominant_value, missing, too_easy, no_signal.
    """
    flags = []
    if stats["n_rows"] < min_rows:
        flags.append("small")
    if stats["n_unique_y"] < min_unique_y:
        flags.append("few_unique_y")
    if stats["top_frac"] > max_top_frac:
        flags.append("dominant_value")
    if stats["missing_frac"] > max_missing_frac:
        flags.append("missing")
    lin, gb = stats["lin_r2"], stats["gbdt_r2"]
    if np.isfinite(lin) and lin >= easy_r2:
        flags.append("too_easy")
    if not np.isfinite(gb) or gb < min_gbdt_r2:
        flags.append("no_signal")
    return flags


def find_duplicates(tasks: dict[str, TaskData]) -> dict[str, str]:
    """Map each duplicate to the first dataset (in input order) it duplicates.

    Uses the strict target fingerprint (z-scored 101-quantile grid plus n), which
    matches exact and affine-rescaled copies, the common OpenML re-upload pattern.

    Args:
        tasks: Name -> data, in priority order (earlier names are kept).

    Returns:
        {duplicate_name: kept_name}.
    """
    seen: dict[str, str] = {}
    dups: dict[str, str] = {}
    for name, data in tasks.items():
        fp = fingerprint(data)
        if fp is None:
            continue
        if fp in seen:
            dups[name] = seen[fp]
        else:
            seen[fp] = name
    return dups
