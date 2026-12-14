"""Paired reshaping_on vs reshaping_off held-out CRPS verdict.

Negative mean diff (on - off) beyond ~2*SE = reshaping helped. Reads the CSVs
written by ``experiments.tabarena.run`` at ``kaggle/output/heldout_reshaping_{on,off}.csv``.
"""

from pathlib import Path

import pandas as pd


def _load(tag: str) -> pd.DataFrame:
    return pd.read_csv(Path("kaggle/output") / f"heldout_reshaping_{tag}.csv")


def main() -> None:
    from tabzz.eval.stats import paired_task_level

    on, off = _load("on"), _load("off")
    r = paired_task_level(on, off)
    print(f"on mean CRPS  = {on['crps'].mean():.4f}   off mean CRPS = {off['crps'].mean():.4f}")
    print(
        f"on - off = {r.mean:+.4f}  task-SE {r.se_task:.4f} "
        f"(split-SE {r.se_split:.4f})  t={r.t:+.2f}"
    )
    print(
        f"95% CI {r.ci95[0]:+.4f}..{r.ci95[1]:+.4f}  MDE80 {r.mde80:.4f}  "
        f"tasks favoring on {r.frac_tasks_favoring_a:.0%}  (n_tasks={r.n_tasks})"
    )
    print("reshaping HELPED" if r.ci95[1] < 0 else "null / no help")


if __name__ == "__main__":
    main()
