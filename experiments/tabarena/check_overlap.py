"""Assert the OpenML dev pool and the BeyondArena eval set share no dataset (F19).

Usage::

    python -m experiments.tabarena.check_overlap --split-types random,grouped,temporal
"""

import argparse

from tabzz.eval.tabarena import BeyondArenaSource
from tabzz.eval.tabarena.overlap import assert_disjoint, group_warnings, load_dev_pool


def main() -> None:
    """Load both pools and run the guard."""
    p = argparse.ArgumentParser()
    p.add_argument("--suite", type=int, default=335)
    p.add_argument("--split-types", default="random")
    p.add_argument("--max-instances", type=int, default=10000)
    args = p.parse_args()

    dev = load_dev_pool(suite_id=args.suite)

    ev_src = BeyondArenaSource(
        max_instances=args.max_instances, task_types=tuple(args.split_types.split(","))
    )
    ev = [(s.name, ev_src.load_task(s.task_id)) for s in ev_src.list_regression_tasks()]
    warnings = assert_disjoint(dev, ev)
    for kind, ws in group_warnings(warnings).items():
        print(f"{len(ws)} {kind} warning(s):")
        for w in ws:
            print(f"  {w}")
    print(f"OK: {len(dev)} dev datasets and {len(ev)} eval datasets are disjoint")


if __name__ == "__main__":
    main()
