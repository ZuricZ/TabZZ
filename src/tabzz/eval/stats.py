"""Paired arm comparisons with task-level uncertainty (audit F16).

Splits of the same task are correlated, so the SE of a paired difference must
be computed over task means, not over splits (the old per-split SE overstated
significance ~1.5x). Seeds are averaged per split first; their SD is reported.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class PairedResult:
    """Paired difference a − b (negative = a better for a loss).

    Attributes:
        mean: Mean of per-task mean differences.
        se_task: SE over tasks (the one to use).
        se_split: Naive SE over splits (for comparison only).
        t: T-statistic with df = n_tasks - 1.
        df: Degrees of freedom (n_tasks - 1).
        p_value: Two-sided p-value from t-distribution.
        mde80: Minimum detectable effect at 80% power; (t_975 + t_80) * se_task.
        ci95: T-interval CI; mean ± t_{0.975, df} * se_task.
        ci95_boot: Bootstrap percentile 95% CI (for comparison only).
        n_tasks: Number of tasks.
        n_splits: Number of paired splits.
        frac_tasks_favoring_a: Fraction of tasks with mean difference < 0.
        seed_sd: Mean across splits with >=2 seeds of the SD over seeds,
            pooled across both arms. NaN if no splits have >=2 seeds.
    """

    mean: float
    se_task: float
    se_split: float
    t: float
    df: int
    p_value: float
    mde80: float
    ci95: tuple[float, float]
    ci95_boot: tuple[float, float]
    n_tasks: int
    n_splits: int
    frac_tasks_favoring_a: float
    seed_sd: float


def _seed_mean(
    df: pd.DataFrame, key: list[str], value: str
) -> tuple[pd.DataFrame, dict[tuple, float]]:
    """Average over seeds per key, return aggregated frame and seed SDs by split.

    Returns:
        (aggregated frame, dict mapping (key tuple) -> seed_sd or nan if <2 seeds)
    """
    if "seed" not in df.columns:
        return df[key + [value]], {}

    # For each key, compute SD over seeds and count of seeds
    seed_counts = df.groupby(key)["seed"].nunique()
    seed_sds = df.groupby(key)[value].std(ddof=1).fillna(0.0)

    # Build dict: only report SD if >=2 seeds, else nan
    seed_sd_dict = {}
    for k, count in seed_counts.items():
        if count >= 2:
            seed_sd_dict[k] = float(seed_sds[k])
        else:
            seed_sd_dict[k] = np.nan

    aggregated = df.groupby(key, as_index=False)[value].mean()
    return aggregated, seed_sd_dict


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
        ValueError: If fewer than 2 tasks pair up, if key sets differ,
            if duplicates remain after seed-average, if value has NaN,
            or if log_ratio=True with value <= 0.
    """
    k = list(key)

    # Check for NaN in value before processing
    if a[value].isna().any() or b[value].isna().any():
        raise ValueError(f"NaN found in {value} column")

    # Seed averaging and seed SD collection
    a1, a_seed_sd = _seed_mean(a, k, value)
    b1, b_seed_sd = _seed_mean(b, k, value)

    # Validate key sets match
    a_keys = set(tuple(row) for row in a1[k].values)
    b_keys = set(tuple(row) for row in b1[k].values)
    if a_keys != b_keys:
        a_only = len(a_keys - b_keys)
        b_only = len(b_keys - a_keys)
        raise ValueError(
            f"Key sets differ after seed-average: {a_only} unmatched in a, {b_only} unmatched in b"
        )

    # Merge with one_to_one validation to catch duplicates
    try:
        m = a1.merge(b1, on=k, suffixes=("_a", "_b"), validate="one_to_one")
    except pd.errors.MergeError as e:
        raise ValueError(f"Duplicate keys remain after seed-average: {e}") from e

    # Compute differences
    va, vb = m[f"{value}_a"].to_numpy(float), m[f"{value}_b"].to_numpy(float)

    if log_ratio:
        if (va <= 0).any() or (vb <= 0).any():
            raise ValueError("log_ratio=True but value contains values <= 0")
        m["d"] = np.log(va / vb)
    else:
        m["d"] = va - vb

    # Compute per-task means
    per_task = m.groupby(k[0])["d"].mean().to_numpy()
    n_t, n_s = len(per_task), len(m)
    if n_t < 2:
        raise ValueError(f"need >= 2 paired tasks, got {n_t}")

    df = n_t - 1
    mean = float(per_task.mean())
    se_task = float(per_task.std(ddof=1) / np.sqrt(n_t))
    se_split = float(m["d"].std(ddof=1) / np.sqrt(n_s))

    # T-statistic and p-value, handling degenerate case
    if se_task > 0:
        t = mean / se_task
    else:
        t = 0.0 if mean == 0 else (float("inf") if mean > 0 else float("-inf"))

    if se_task > 0:
        p_value = 2 * (1 - stats.t.cdf(abs(t), df=df))
    else:
        p_value = 1.0 if mean == 0 else 0.0

    # T-interval CI
    t_975 = stats.t.ppf(0.975, df=df)
    ci_lo = mean - t_975 * se_task
    ci_hi = mean + t_975 * se_task

    # MDE at 80% power
    t_80 = stats.t.ppf(0.8, df=df)
    mde80 = (t_975 + t_80) * se_task

    # Bootstrap percentile CI (for comparison only)
    rng = np.random.default_rng(seed)
    boots = rng.choice(per_task, size=(n_boot, n_t), replace=True).mean(axis=1)
    ci95_boot = (float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975)))

    # Seed SD: average only over splits with >=2 seeds, pooled across arms
    seed_sds_list = []
    for key_tuple in a_seed_sd:
        if key_tuple in a_seed_sd and not np.isnan(a_seed_sd[key_tuple]):
            seed_sds_list.append(a_seed_sd[key_tuple])
        if key_tuple in b_seed_sd and not np.isnan(b_seed_sd[key_tuple]):
            seed_sds_list.append(b_seed_sd[key_tuple])

    if seed_sds_list:
        seed_sd = float(np.mean(seed_sds_list))
    else:
        seed_sd = np.nan

    return PairedResult(
        mean=mean,
        se_task=se_task,
        se_split=se_split,
        t=t,
        df=df,
        p_value=p_value,
        mde80=mde80,
        ci95=(ci_lo, ci_hi),
        ci95_boot=ci95_boot,
        n_tasks=n_t,
        n_splits=n_s,
        frac_tasks_favoring_a=float((per_task < 0).mean()),
        seed_sd=seed_sd,
    )
