"""Orchestrate TabArena regression evaluation, and aggregate the results.

For each task in the requested pool, and each of its predefined splits, the
runner preprocesses (fitting on train rows only), packs the split into a
:class:`SyntheticBatch`, asks the :class:`Predictor` for test quantiles, and
scores them against both the ground truth (CRPS, RMSE, crossing rate) and a GBDT
reference (regret). :func:`summarize` / :func:`to_csv` / :func:`format_summary`
turn the flat per-split records into a leaderboard-style report (no pandas).

The held-out pool is guarded: scoring it requires an explicit opt-in so the final
reporting split cannot be consumed by accident during development.
"""

import csv
from dataclasses import asdict, dataclass, field

import torch

from tabzz.eval.metrics import crossing_rate
from tabzz.eval.tabarena.loader import TabArenaSource, TaskSpec
from tabzz.eval.tabarena.pipeline import Predictor, batch_from_split, preprocess_split
from tabzz.losses.crps import crps_from_quantiles


@dataclass
class SplitRecord:
    """Scored result for one task split."""

    task_id: int
    repeat: int
    fold: int
    n_test: int
    crps: float
    rmse: float
    ref_crps: float
    regret: float
    crossing_rate: float


@dataclass
class RunResult:
    """All per-split records from one evaluation run."""

    pool: str
    mode: str
    records: list[SplitRecord] = field(default_factory=list)


def _tau(num_quantiles: int) -> torch.Tensor:
    return torch.linspace(0.0, 1.0, num_quantiles + 2)[1:-1]


def evaluate_task(
    spec: TaskSpec,
    source: TabArenaSource,
    predictor: Predictor,
    reference,
    num_quantiles: int = 999,
    splits_per_task: int | None = None,
    device: str = "cpu",
) -> list[SplitRecord]:
    """Score every (or the first ``splits_per_task``) splits of one task.

    Args:
        spec: Task to evaluate.
        source: Data source providing the task data and its splits.
        predictor: Model-side strategy returning test quantiles.
        reference: A callable ``reference(batch) -> Tensor(B,)`` giving the GBDT
            reference CRPS (e.g. :class:`RegretBaseline`).
        num_quantiles: Quantile-grid size (must match the predictor's head).
        splits_per_task: If set, evaluate only the first N splits (for speed).
        device: Torch device string.

    Returns:
        A list of :class:`SplitRecord`, one per evaluated split.
    """
    data = source.load_task(spec.task_id)
    splits = source.load_splits(spec.task_id)
    if splits_per_task is not None:
        splits = splits[:splits_per_task]
    tau = _tau(num_quantiles).to(device)
    records: list[SplitRecord] = []

    for sp in splits:
        X_num, y_std, _ = preprocess_split(data.X, data.y, data.categorical_mask, sp.train_idx)
        batch = batch_from_split(X_num, y_std, sp.train_idx, sp.test_idx, device=device)
        q_np = predictor.predict(X_num, y_std, sp, batch)
        q = torch.as_tensor(q_np, dtype=torch.float32, device=device)
        y_test = batch.y[0, len(sp.train_idx) :]

        crps = float(crps_from_quantiles(q, y_test, tau).mean().item())
        median = q[:, q.shape[1] // 2]
        rmse = float((median - y_test).pow(2).mean().sqrt().item())
        ref_crps = float(reference(batch)[0].item())
        records.append(
            SplitRecord(
                task_id=spec.task_id,
                repeat=sp.repeat,
                fold=sp.fold,
                n_test=len(sp.test_idx),
                crps=crps,
                rmse=rmse,
                ref_crps=ref_crps,
                regret=crps - ref_crps,
                crossing_rate=float(crossing_rate(q).item()),
            )
        )
    return records


def run_tabarena(
    source: TabArenaSource,
    pool_specs: list[TaskSpec],
    predictor: Predictor,
    reference,
    *,
    pool: str = "dev",
    mode: str = "in_context",
    num_quantiles: int = 999,
    splits_per_task: int | None = None,
    device: str = "cpu",
    allow_held_out: bool = False,
) -> RunResult:
    """Evaluate a pool of tasks and collect scored per-split records.

    Args:
        source: Data source for task data and splits.
        pool_specs: Task specs to evaluate (already filtered to one pool).
        predictor: Model-side strategy.
        reference: GBDT reference callable ``reference(batch) -> Tensor(B,)``.
        pool: "dev" or "held_out" (used only for the guard and labeling).
        mode: "in_context" or "finetune" (recorded for reporting).
        num_quantiles: Quantile-grid size.
        splits_per_task: Optional cap on splits per task.
        device: Torch device string.
        allow_held_out: Must be True to score the held-out pool.

    Returns:
        A :class:`RunResult` with all per-split records.

    Raises:
        PermissionError: If ``pool == "held_out"`` and ``allow_held_out`` is False.
    """
    if pool == "held_out" and not allow_held_out:
        raise PermissionError(
            "Refusing to score the held-out pool without allow_held_out=True "
            "(this is the final-reporting split; do not peek during development)."
        )
    result = RunResult(pool=pool, mode=mode)
    for spec in pool_specs:
        result.records.extend(
            evaluate_task(
                spec,
                source,
                predictor,
                reference,
                num_quantiles=num_quantiles,
                splits_per_task=splits_per_task,
                device=device,
            )
        )
    return result


# --- Reporting ---------------------------------------------------------------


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
