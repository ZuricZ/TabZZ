"""Guard against dev-pool / eval-set dataset overlap (audit F19).

The dev pool (OpenML suite 335) and BeyondArena use different id spaces, so
overlap is detected by content (target-quantile fingerprint, row-order
invariant) and by normalized dataset name.
"""

import re

import numpy as np

from tabzz.eval.tabarena.loader import TaskData

_QS = (0.0, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0)


def fingerprint(data: TaskData) -> str:
    """Row-order-invariant signature of a dataset's target.

    Args:
        data: Task data.

    Returns:
        "n|q0,q1,..." with 6 significant digits.
    """
    y = np.asarray(data.y, dtype=float)
    y = y[np.isfinite(y)]
    qs = np.quantile(y, _QS) if y.size else np.array([])
    return f"{y.size}|" + ",".join(f"{v:.6g}" for v in qs)


def normalize_name(name: str) -> str:
    """Lower-case, alphanumerics only."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def assert_disjoint(dev: list[tuple[str, TaskData]], eval_: list[tuple[str, TaskData]]) -> None:
    """Raise if any eval dataset also appears in the dev pool.

    Args:
        dev: (name, data) pairs of the training/dev pool.
        eval_: (name, data) pairs of the evaluation set.

    Raises:
        ValueError: Listing every overlapping pair.
    """
    by_fp = {fingerprint(d): n for n, d in dev}
    by_name = {normalize_name(n): n for n, _ in dev}
    hits = []
    for n, d in eval_:
        fp = fingerprint(d)
        if fp in by_fp:
            hits.append(f"{n} ~ {by_fp[fp]} (content)")
        elif normalize_name(n) in by_name and not normalize_name(n).isdigit():
            hits.append(f"{n} ~ {by_name[normalize_name(n)]} (name)")
    if hits:
        raise ValueError("dev/eval overlap: " + "; ".join(hits))
