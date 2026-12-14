"""Build the OpenML regression training corpus manifest (plan B after G2).

Step 1 (seconds): list OpenML regression tasks, filter by size and realness, and exclude
the validation (OpenML-335 held-out) and test benchmark (all BeyondArena regression
datasets) by name. Step 2 (``--verify``, downloads every candidate): drop any candidate
whose content matches a val/test dataset (strict fingerprint) and record coarse warnings.

Examples:
    python -m experiments.corpus.build_regression_corpus
    python -m experiments.corpus.build_regression_corpus --verify
"""

import argparse
from pathlib import Path

import pandas as pd

OUT = Path(__file__).parent / "regression_corpus.csv"


def _val_test_pools():
    """(name, TaskData) for the val pool (OpenML-335 held-out) and the test pool."""
    from tabzz.eval.tabarena import BeyondArenaSource, build_partition, default_source

    oml = default_source()
    ids = [s.task_id for s in oml.list_regression_tasks()]
    val = [(f"openml-{t}", oml.load_task(t)) for t in build_partition(ids, 0.4, 0)["held_out"]]
    ba = BeyondArenaSource()
    specs = ba.list_regression_tasks()
    held = set(build_partition([s.task_id for s in specs], 0.4, 0)["held_out"])
    test = [(s.name, ba.load_task(s.task_id)) for s in specs if s.task_id in held]
    return val + test


def main() -> None:
    """List, filter, optionally verify, and write the manifest."""
    import openml
    from openml.tasks import TaskType

    from tabzz.eval.tabarena import build_partition
    from tabzz.eval.tabarena.beyondarena import load_metadata
    from tabzz.eval.tabarena.corpus import select_candidates

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true", help="Download and fingerprint-check.")
    p.add_argument("--min-rows", type=int, default=500)
    p.add_argument("--max-rows", type=int, default=200_000)
    p.add_argument("--max-features", type=int, default=100)
    args = p.parse_args()

    tasks = openml.tasks.list_tasks(
        task_type=TaskType.SUPERVISED_REGRESSION, output_format="dataframe"
    )
    suite = openml.study.get_suite(335)
    val_tids = set(build_partition([int(t) for t in suite.tasks], 0.4, 0)["held_out"])
    val_names = tasks.loc[tasks["tid"].isin(val_tids), "name"].tolist()
    test_names = [r["dataset_name"] for r in load_metadata()]
    out = select_candidates(
        tasks[~tasks["tid"].isin(val_tids)],
        exclude_names=val_names + test_names,
        min_rows=args.min_rows,
        max_rows=args.max_rows,
        max_features=args.max_features,
    )
    cols = ["tid", "did", "name", "NumberOfInstances", "NumberOfFeatures", "target_feature"]
    out = out[cols].rename(columns={"NumberOfInstances": "n_rows", "NumberOfFeatures": "n_cols"})
    print(
        f"{len(tasks)} regression tasks -> {len(out)} candidates "
        f"(excluded {len(val_names)} val + {len(test_names)} test names)",
        flush=True,
    )

    if args.verify:
        from tabzz.eval.tabarena.corpus import OpenMLTaskListSource
        from tabzz.eval.tabarena.overlap import assert_disjoint

        pools = _val_test_pools()
        src = OpenMLTaskListSource(out["tid"].tolist())
        status, notes = [], []
        for i, (tid, name) in enumerate(zip(out["tid"], out["name"], strict=True)):
            try:
                data = src.load_task(int(tid))
            except Exception as e:  # download / parse / non-numeric target: drop, keep going
                status.append("error")
                notes.append(f"{type(e).__name__}: {e}"[:200])
            else:
                try:
                    warns = assert_disjoint([(name, data)], pools)
                    status.append("ok")
                    notes.append("; ".join(warns))
                except ValueError as e:
                    status.append("overlap")
                    notes.append(str(e).splitlines()[0])
            print(f"[{i + 1}/{len(out)}] {name}: {status[-1]} {notes[-1][:120]}", flush=True)
        out = out.assign(status=status, note=notes)
        print(pd.Series(status).value_counts().to_string())

    out.to_csv(OUT, index=False)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
