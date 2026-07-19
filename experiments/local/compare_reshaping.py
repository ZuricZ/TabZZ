"""Paired reshaping_on vs reshaping_off held-out CRPS verdict.

Negative mean diff (on - off) beyond ~2*SE = reshaping helped. Reads the CSVs
written by ``experiments.tabarena.run`` at ``kaggle/output/heldout_reshaping_{on,off}.csv``.
"""

from pathlib import Path

import numpy as np
import pandas as pd


def _load(tag: str) -> pd.DataFrame:
    return pd.read_csv(Path("kaggle/output") / f"heldout_reshaping_{tag}.csv")


def main() -> None:
    on, off = _load("on"), _load("off")
    m = on.merge(off, on=["task_id", "repeat", "fold"], suffixes=("_on", "_off"))
    d = m["crps_on"].to_numpy() - m["crps_off"].to_numpy()
    n = len(d)
    se = float(np.std(d, ddof=1) / n**0.5) if n > 1 else float("nan")
    print(f"on mean CRPS  = {on['crps'].mean():.4f}")
    print(f"off mean CRPS = {off['crps'].mean():.4f}")
    verdict = "reshaping HELPED" if d.mean() < -2 * se else "null/no help"
    print(f"[verdict] on - off = {d.mean():+.4f} +/- {se:.4f} (n={n})  -> {verdict}")


if __name__ == "__main__":
    main()
