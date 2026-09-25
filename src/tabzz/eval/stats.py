"""Paired arm comparisons with task-level uncertainty (audit F16).

Splits of the same task are correlated, so the SE of a paired difference must
be computed over task means, not over splits (the old per-split SE overstated
significance ~1.5x). Seeds are averaged per split first; their SD is reported.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PairedResult:
    """Paired difference a − b (negative = a better for a loss).

    Attributes:
        mean: Mean of per-task mean differences.
        se_task: SE over tasks (the one to use).
        se_split: Naive SE over splits (for comparison only).
        t: mean / se_task.
        mde80: Minimum detectable effect at 80% power, 2.8·se_task.
        ci95: Bootstrap-over-tasks 95% interval.
        n_tasks: Number of tasks.
        n_splits: Number of paired splits.
        frac_tasks_favoring_a: Fraction of tasks with mean difference < 0.
        seed_sd: Mean across splits of the SD over seeds of arm a (0 if one seed).
    """

    mean: float
    se_task: float
    se_split: float
    t: float
    mde80: float
    ci95: tuple[float, float]
    n_tasks: int
    n_splits: int
    frac_tasks_favoring_a: float
    seed_sd: float


def _seed_mean(df: pd.DataFrame, key: list[str], value: str) -> tuple[pd.DataFrame, float]:
    if "seed" not in df.columns:
        return df[key + [value]], 0.0
    sd = float(df.groupby(key)[value].std(ddof=1).fillna(0.0).mean())
    return df.groupby(key, as_index=False)[value].mean(), sd


def paired_task_level(
    a: pd.DataFrame,
    b: pd.DataFrame,
    *,
    value: str = "crps",
    key: tuple[str, ...] = ("task_id", "repeat", "fold"),
    log_ratio: bool = False,
    n_boot: int = 2000,
    seed: int = 0,
) -> PairedResult:
    """Compare arm a against arm b, paired per split, uncertainty over tasks.

    Args:
        a: Records of arm a (columns: key..., value, optional "seed").
        b: Records of arm b.
        value: Metric column.
        key: Split identity columns; the first must be the task column.
        log_ratio: Use log(a/b) instead of a − b.
        n_boot: Bootstrap resamples over tasks.
        seed: Bootstrap RNG seed.

    Returns:
        PairedResult.

    Raises:
        ValueError: If fewer than 2 tasks pair up.
    """
    k = list(key)
    a1, seed_sd = _seed_mean(a, k, value)
    b1, _ = _seed_mean(b, k, value)
    m = a1.merge(b1, on=k, suffixes=("_a", "_b"))
    va, vb = m[f"{value}_a"].to_numpy(float), m[f"{value}_b"].to_numpy(float)
    m["d"] = np.log(va / vb) if log_ratio else va - vb
    per_task = m.groupby(k[0])["d"].mean().to_numpy()
    n_t, n_s = len(per_task), len(m)
    if n_t < 2:
        raise ValueError(f"need >= 2 paired tasks, got {n_t}")
    mean = float(per_task.mean())
    se_task = float(per_task.std(ddof=1) / np.sqrt(n_t))
    se_split = float(m["d"].std(ddof=1) / np.sqrt(n_s))
    rng = np.random.default_rng(seed)
    boots = rng.choice(per_task, size=(n_boot, n_t), replace=True).mean(axis=1)
    return PairedResult(
        mean=mean,
        se_task=se_task,
        se_split=se_split,
        t=mean / se_task if se_task > 0 else float("inf") * np.sign(mean),
        mde80=2.8 * se_task,
        ci95=(float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))),
        n_tasks=n_t,
        n_splits=n_s,
        frac_tasks_favoring_a=float((per_task < 0).mean()),
        seed_sd=seed_sd,
    )
