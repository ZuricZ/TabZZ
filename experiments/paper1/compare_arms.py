"""Paired task-level comparison of two arms (e.g. tilt vs uniform), seed-matched.

Usage:
    python -m experiments.paper1.compare_arms --a runs/x/lr1e-06_g0.003_s{0..4}.csv \
        --b runs/y/lr1e-06_g0.003_s{0..4}.csv --exclude-tasks 31

The writeup excludes task 31 (qsar_tid_11) from every comparison; pass ``--exclude-tasks 31``
to reproduce its numbers. To compare an arm with the released model, pass the released model's
eval CSV once per seed of the other arm.
"""

import argparse
from pathlib import Path

import pandas as pd

from tabzz.eval.stats import paired_task_level


def _load(paths: list[Path]) -> pd.DataFrame:
    return pd.concat(
        [pd.read_csv(p).assign(seed=i) for i, p in enumerate(paths)], ignore_index=True
    )


def compare(a_csvs: list[Path], b_csvs: list[Path], exclude_tasks: list[int] | None = None) -> dict:
    """Arm a minus arm b, seeds averaged per split, SE over tasks.

    Args:
        a_csvs: One eval CSV per seed of arm a, in seed order.
        b_csvs: The same seeds of arm b, in the same order.
        exclude_tasks: Task ids dropped from both arms before the comparison.

    Returns:
        Dict with diff, se_task, ci_lo, ci_hi, ci_lo_boot, ci_hi_boot, p, p_wilcoxon,
        frac_tasks_favoring_a, n_tasks, n_seeds.

    Raises:
        ValueError: If the arms have different seed counts or none.
    """
    if not a_csvs or len(a_csvs) != len(b_csvs):
        raise ValueError(f"need matching seed lists, got {len(a_csvs)} vs {len(b_csvs)} seeds")
    a, b = _load(a_csvs), _load(b_csvs)
    if exclude_tasks:
        a = a[~a["task_id"].isin(exclude_tasks)]
        b = b[~b["task_id"].isin(exclude_tasks)]
    r = paired_task_level(a, b)
    return dict(
        diff=r.mean,
        se_task=r.se_task,
        ci_lo=r.ci95[0],
        ci_hi=r.ci95[1],
        ci_lo_boot=r.ci95_boot[0],
        ci_hi_boot=r.ci95_boot[1],
        p=r.p_value,
        p_wilcoxon=r.wilcoxon_p,
        frac_tasks_favoring_a=r.frac_tasks_favoring_a,
        n_tasks=r.n_tasks,
        n_seeds=len(a_csvs),
    )


def main() -> None:
    """CLI: print the paired comparison."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--a", nargs="+", type=Path, required=True)
    p.add_argument("--b", nargs="+", type=Path, required=True)
    p.add_argument("--exclude-tasks", nargs="*", type=int, default=[])
    args = p.parse_args()
    for k, v in compare(args.a, args.b, exclude_tasks=args.exclude_tasks).items():
        print(f"{k:<24}{v}")


if __name__ == "__main__":
    main()
