"""Read the held-out eval CSVs and print the tilt-vs-uniform verdict.

Criterion A: paired mean held-out CRPS, real_tilt vs real_uniform (and the
synthetic pair as the null control), excluding the pre-registered dev folds.
Criterion B: the same restricted to the pre-registered tilted-region task ids.
Expects CSVs written by ``experiments.tabarena.run`` at
``kaggle/output/heldout_<tag>.csv`` with columns task_id, repeat, fold, crps,
ref_score.
"""

from pathlib import Path

import pandas as pd


def _load(tag: str) -> pd.DataFrame:
    return pd.read_csv(Path("kaggle/output") / f"heldout_{tag}.csv")


def main() -> None:
    import argparse

    from tabzz.eval.slices import load_slice
    from tabzz.eval.stats import paired_task_level

    p = argparse.ArgumentParser()
    p.add_argument("--slice", required=True, help="JSON from freeze_tilted_slice (pre-registered)")
    args = p.parse_args()
    sl = load_slice(args.slice)
    tag_pairs = (
        ("tabpfn_real_tilt", "tabpfn_real_uniform"),
        ("tabpfn_synth_tilt", "tabpfn_synth_uniform"),
    )
    for tilt_tag, unif_tag in tag_pairs:
        try:
            t, u = _load(tilt_tag), _load(unif_tag)
            t, u = t[~t["fold"].isin(sl["folds"])], u[~u["fold"].isin(sl["folds"])]
            a = paired_task_level(t, u)
            print(
                f"[A] {tilt_tag} - {unif_tag}: {a.mean:+.4f} task-SE {a.se_task:.4f} "
                f"CI {a.ci95[0]:+.4f}..{a.ci95[1]:+.4f} (tasks={a.n_tasks})"
            )
            ts, us = t[t["task_id"].isin(sl["task_ids"])], u[u["task_id"].isin(sl["task_ids"])]
            if ts["task_id"].nunique() >= 2:
                b = paired_task_level(ts, us)
                print(
                    f"[B] pre-registered tilted slice: {b.mean:+.4f} "
                    f"task-SE {b.se_task:.4f} (tasks={b.n_tasks})"
                )
            else:
                print("[B] pre-registered tilted slice has < 2 tasks; not reported")
        except ValueError as e:
            print(f"[{tilt_tag} - {unif_tag}] skipped: {e}")
            continue


if __name__ == "__main__":
    main()
