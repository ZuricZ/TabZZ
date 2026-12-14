"""Pre-registered evaluation slices (audit F17).

The "tilted region" slice must be fixed before any arm is evaluated, from the
*released* model's regret on folds that are then excluded from the arm
comparison, selecting it from an arm's own test CRPS is outcome-dependent
selection (regression to the mean).
"""

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd


def freeze_tilted_slice(
    released: pd.DataFrame,
    path: str | Path,
    *,
    folds: tuple[int, ...] = (0,),
    threshold: float = 0.0,
    overwrite: bool = False,
) -> list[int]:
    """Select tasks where the reference beats the released model and freeze them.

    Args:
        released: Released-model records with task_id, fold, crps, ref_score.
        path: JSON output path.
        folds: Folds used for selection (exclude them from arm comparisons).
        threshold: Minimum mean (crps − ref_score) to count as tilted.
        overwrite: Allow replacing an existing slice file.

    Returns:
        Sorted selected task ids.

    Raises:
        FileExistsError: If the file exists and overwrite is False.

    Note:
        ``folds`` refers to fold numbers only, it does not disambiguate
        repeats. With ``n_repeats > 1`` a fold number is reused across
        repeats, so ``released[released["fold"].isin(folds)]`` selects that
        fold from every repeat, not just one. Restrict ``released`` to a
        single repeat before calling this when ``n_repeats > 1`` (Phase-2
        note; M10).
    """
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"{path} exists; slices are pre-registered, pass overwrite=True deliberately"
        )
    sel = released[released["fold"].isin(folds)]
    gap = (sel["crps"] - sel["ref_score"]).groupby(sel["task_id"]).mean()
    ids = sorted(int(t) for t in gap[gap > threshold].index)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "task_ids": ids,
                "folds": list(folds),
                "threshold": threshold,
                "created": datetime.now(UTC).isoformat(),
            },
            indent=2,
        )
    )
    return ids


def load_slice(path: str | Path) -> dict:
    """Load a frozen slice.

    Args:
        path: JSON written by freeze_tilted_slice.

    Returns:
        {"task_ids": [...], "folds": [...]}.
    """
    d = json.loads(Path(path).read_text())
    return {"task_ids": d["task_ids"], "folds": d["folds"]}
