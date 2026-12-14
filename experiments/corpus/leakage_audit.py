"""Cross-check every BeyondArena regression dataset against the whole training pool.

Signals, robust to renaming, subsampling and column changes:

* ``y_overlap``: share of the BeyondArena dataset's distinct target values (rounded to
  6 significant digits) that also occur in the pool dataset. For a continuous target a
  high share means a common source even if rows were subsampled or columns dropped.
* ``col_jaccard``: Jaccard similarity of normalized feature-name sets.
* shape and name similarity, for context.

Pool = every candidate in ``regression_corpus.csv`` (any status) plus all OpenML suite-335
tasks. Writes ``leakage_audit.csv`` with every pair that trips a signal.

Example:
    python -m experiments.corpus.leakage_audit
"""

import re
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
Y_OVERLAP = 0.3
COL_JACCARD = 0.5


def _norm_cols(cols) -> set[str]:
    return {re.sub(r"[^a-z0-9]", "", str(c).lower()) for c in cols} - {""}


def _sim(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def _y_values(y) -> np.ndarray:
    y = pd.to_numeric(pd.Series(y), errors="coerce").to_numpy(dtype=float)
    y = y[np.isfinite(y)]
    return np.unique(np.array([float(f"{v:.6g}") for v in y]))


def _pool() -> list[dict]:
    import openml

    man = pd.read_csv(HERE / "regression_corpus.csv")
    suite = openml.study.get_suite(335)
    tids = sorted(set(man["tid"].astype(int)) | {int(t) for t in suite.tasks})
    out = []
    for i, tid in enumerate(tids):
        try:
            task = openml.tasks.get_task(tid, download_splits=False)
            ds = task.get_dataset()
            X, y, _, _ = ds.get_data(target=task.target_name)
            out.append(
                {
                    "tid": tid,
                    "name": ds.name,
                    "n": len(y),
                    "d": X.shape[1],
                    "cols": _norm_cols(X.columns),
                    "y": _y_values(y),
                }
            )
        except Exception as e:
            print(f"pool skip {tid}: {type(e).__name__}", flush=True)
            continue
        if (i + 1) % 25 == 0:
            print(f"pool {i + 1}/{len(tids)}", flush=True)
    return out


def main() -> None:
    """Score every (BeyondArena, pool) pair and write the flagged ones."""
    from tabzz.eval.tabarena.beyondarena import _load_table, load_metadata

    pool = _pool()
    rows = []
    for r in load_metadata():
        name, target = r["dataset_name"], r["target_name"]
        try:
            df = _load_table(name)
        except Exception as e:
            print(f"{name}: UNLOADABLE ({type(e).__name__}), not audited", flush=True)
            continue
        cols = _norm_cols(c for c in df.columns if c != target)
        yb = _y_values(df[target])
        for p in pool:
            yo = float(np.isin(yb, p["y"]).mean()) if len(yb) else 0.0
            cj = len(cols & p["cols"]) / max(1, len(cols | p["cols"]))
            if yo >= Y_OVERLAP or cj >= COL_JACCARD:
                rows.append(
                    {
                        "beyondarena": name,
                        "ba_rows": len(df),
                        "ba_unique_y": len(yb),
                        "pool_tid": p["tid"],
                        "pool_name": p["name"],
                        "pool_rows": p["n"],
                        "y_overlap": round(yo, 3),
                        "col_jaccard": round(cj, 3),
                        "name_sim": round(_sim(name, p["name"]), 2),
                    }
                )
        n_hit = sum(1 for x in rows if x["beyondarena"] == name)
        print(f"{name}: {n_hit} flagged pairs", flush=True)
    out = pd.DataFrame(rows).sort_values(["beyondarena", "y_overlap"], ascending=[True, False])
    out.to_csv(HERE / "leakage_audit.csv", index=False)
    print(
        f"\n{out['beyondarena'].nunique()} of {len(load_metadata())} BeyondArena datasets "
        f"have at least one flagged pool match; {len(out)} pairs"
    )


if __name__ == "__main__":
    main()
