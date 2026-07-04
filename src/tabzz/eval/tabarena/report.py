"""Aggregate per-split records into a leaderboard-style summary and CSV.

Kept dependency-light (no pandas): a summary dict, a plain-text table, and a
hand-rolled CSV writer, so reporting works in the runtime environment without
the optional dev extras.
"""

import csv
from dataclasses import asdict

from tabzz.eval.tabarena.runner import RunResult


def summarize(result: RunResult) -> dict[str, float]:
    """Aggregate a run into headline numbers.

    Args:
        result: The run to summarize.

    Returns:
        Dict with mean CRPS/RMSE/regret, the fraction of splits with positive
        regret (the tilted region), the mean crossing rate, the win rate against
        the reference, the split count, and the task count.
    """
    recs = result.records
    n = len(recs)
    if n == 0:
        return {"n_splits": 0, "n_tasks": 0}
    mean = lambda key: sum(getattr(r, key) for r in recs) / n  # noqa: E731
    return {
        "mean_crps": mean("crps"),
        "mean_rmse": mean("rmse"),
        "mean_ref_crps": mean("ref_crps"),
        "mean_regret": mean("regret"),
        "tilted_frac": sum(1 for r in recs if r.regret > 0.0) / n,
        "win_rate_vs_ref": sum(1 for r in recs if r.regret < 0.0) / n,
        "mean_crossing_rate": mean("crossing_rate"),
        "n_splits": n,
        "n_tasks": len({r.task_id for r in recs}),
    }


def to_csv(result: RunResult, path: str) -> None:
    """Write all per-split records to a CSV file.

    Args:
        result: The run whose records to write.
        path: Destination CSV path.
    """
    if not result.records:
        return
    fields = list(asdict(result.records[0]).keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for rec in result.records:
            writer.writerow(asdict(rec))


def format_summary(result: RunResult) -> str:
    """Render a run summary as an aligned plain-text block.

    Args:
        result: The run to render.

    Returns:
        A human-readable multi-line summary string.
    """
    s = summarize(result)
    if s["n_splits"] == 0:
        return f"[{result.pool}/{result.mode}] no splits scored."
    lines = [f"TabArena regression — pool={result.pool} mode={result.mode}"]
    order = [
        "n_tasks",
        "n_splits",
        "mean_crps",
        "mean_ref_crps",
        "mean_regret",
        "win_rate_vs_ref",
        "tilted_frac",
        "mean_rmse",
        "mean_crossing_rate",
    ]
    for key in order:
        val = s[key]
        lines.append(f"  {key:<20} {val:.4f}" if isinstance(val, float) else f"  {key:<20} {val}")
    return "\n".join(lines)
