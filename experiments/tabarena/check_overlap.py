"""Assert the OpenML dev pool and the BeyondArena eval set share no dataset (F19).

Usage::

    python -m experiments.tabarena.check_overlap --split-types random,grouped,temporal
"""

import argparse

from tabzz.eval.tabarena import BeyondArenaSource, build_partition, default_source
from tabzz.eval.tabarena.overlap import assert_disjoint


def main() -> None:
    """Load both pools and run the guard."""
    p = argparse.ArgumentParser()
    p.add_argument("--suite", type=int, default=335)
    p.add_argument("--split-types", default="random")
    p.add_argument("--max-instances", type=int, default=10000)
    args = p.parse_args()

    dev_src = default_source(suite_id=args.suite)
    specs = dev_src.list_regression_tasks()
    dev_ids = build_partition([s.task_id for s in specs], held_out_frac=0.4, seed=0)["dev"]
    dev = [(str(t), dev_src.load_task(t)) for t in dev_ids]

    ev_src = BeyondArenaSource(max_instances=args.max_instances, task_types=tuple(args.split_types.split(",")))
    ev = [(s.name, ev_src.load_task(s.task_id)) for s in ev_src.list_regression_tasks()]
    assert_disjoint(dev, ev)
    print(f"OK: {len(dev)} dev datasets and {len(ev)} eval datasets are disjoint")


if __name__ == "__main__":
    main()
