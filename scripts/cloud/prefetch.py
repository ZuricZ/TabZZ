"""Download everything a G2 run touches, so training and eval never block on the network.

Released TabICL-v2 regressor weights, the OpenML regression suite (the real-data
training prior's dev pool and the F19 overlap guard) and the BeyondArena held-out
tables. Everything lands in the standard HF / OpenML caches.
"""

import time

import torch


def main() -> None:
    """Fetch weights and datasets, printing what was cached."""
    t0 = time.perf_counter()
    from tabzz.adapters.tabicl_model import _load_pretrained_module

    _load_pretrained_module(torch.device("cpu"))
    print(f"weights: TabICL-v2 regressor cached ({time.perf_counter() - t0:.0f}s)")

    from tabzz.eval.tabarena import BeyondArenaSource, build_partition, default_source

    for name, source in [
        ("openml suite 335", default_source()),
        ("beyondarena", BeyondArenaSource()),
    ]:
        specs = source.list_regression_tasks()
        held_out = set(
            build_partition([s.task_id for s in specs], held_out_frac=0.4, seed=0)["held_out"]
        )
        # OpenML: all tasks (training prior + overlap guard). BeyondArena: held-out only.
        todo = [s for s in specs if name.startswith("openml") or s.task_id in held_out]
        for s in todo:
            source.load_task(s.task_id)
        print(f"{name}: {len(todo)} tasks cached ({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
