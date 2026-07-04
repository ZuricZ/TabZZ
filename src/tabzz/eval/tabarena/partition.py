"""Fixed dev / held-out partition of the TabArena regression tasks.

Splitting the *tasks* (not just the rows) into a development pool and a held-out
pool prevents method-level benchmark overfitting: hyperparameters (ESS fraction,
LoRA rank, anchor weight, rounds, finetuning schedule) are chosen on the dev
pool, and the held-out pool is scored once for the final numbers.

The partition is persisted to ``partition.json`` next to this module so it is
reproducible and reviewable. :func:`build_partition` regenerates it from a live
source's regression-task list; :func:`load_partition` reads it back.
"""

import json
from pathlib import Path

import numpy as np

_PARTITION_PATH = Path(__file__).with_name("partition.json")


def load_partition() -> dict[str, list[int]]:
    """Load the checked-in dev/held-out task partition.

    Returns:
        Dict ``{"dev": [task_id, ...], "held_out": [task_id, ...]}``.

    Raises:
        FileNotFoundError: If ``partition.json`` is missing.
        ValueError: If the two pools overlap.
    """
    with open(_PARTITION_PATH) as f:
        part = json.load(f)
    part = {"dev": list(map(int, part["dev"])), "held_out": list(map(int, part["held_out"]))}
    overlap = set(part["dev"]) & set(part["held_out"])
    if overlap:
        raise ValueError(f"dev and held_out pools overlap: {sorted(overlap)}")
    return part


def build_partition(
    task_ids: list[int], held_out_frac: float = 0.4, seed: int = 0
) -> dict[str, list[int]]:
    """Partition task ids into dev/held-out pools deterministically.

    Args:
        task_ids: All regression task ids to partition.
        held_out_frac: Fraction of tasks reserved for final reporting.
        seed: RNG seed for the shuffle (fixed → reproducible partition).

    Returns:
        Dict ``{"dev": [...], "held_out": [...]}`` with disjoint, sorted pools.
    """
    ids = np.array(sorted(set(int(t) for t in task_ids)))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ids))
    n_held = int(round(len(ids) * held_out_frac))
    held = sorted(int(t) for t in ids[perm[:n_held]])
    dev = sorted(int(t) for t in ids[perm[n_held:]])
    return {"dev": dev, "held_out": held}


def save_partition(partition: dict[str, list[int]]) -> None:
    """Write a dev/held-out partition to ``partition.json``.

    Args:
        partition: Dict with "dev" and "held_out" task-id lists.

    Raises:
        ValueError: If the two pools overlap.
    """
    overlap = set(partition["dev"]) & set(partition["held_out"])
    if overlap:
        raise ValueError(f"dev and held_out pools overlap: {sorted(overlap)}")
    with open(_PARTITION_PATH, "w") as f:
        json.dump(
            {"dev": sorted(partition["dev"]), "held_out": sorted(partition["held_out"])},
            f,
            indent=2,
        )
