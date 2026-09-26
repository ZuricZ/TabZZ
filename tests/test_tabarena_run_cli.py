"""CPU-only, network-free checks that experiments.tabarena.run wires up F19.

Actually running the benchmark needs a device, checkpoints and/or network data,
so this only proves the module imports cleanly and the CLI surface (including
the new --skip-overlap-check flag) is present — no network access.
"""

import importlib
import subprocess
import sys


def test_run_module_imports_without_network():
    importlib.import_module("experiments.tabarena.run")


def test_run_help_lists_skip_overlap_check_flag():
    r = subprocess.run(
        [sys.executable, "-m", "experiments.tabarena.run", "--help"],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    assert "--skip-overlap-check" in r.stdout


def test_run_help_lists_seed_flag():
    """M8: --seed is recorded in every output row's seed column."""
    r = subprocess.run(
        [sys.executable, "-m", "experiments.tabarena.run", "--help"],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    assert "--seed" in r.stdout


def test_select_eval_specs_all_pool_drops_excluded_and_keeps_partition():
    from experiments.tabarena.run import select_eval_specs
    from tabzz.eval.tabarena import TaskSpec, build_partition

    specs = [TaskSpec(task_id=i, name=f"d{i}", n_rows=100, n_features=3) for i in range(10)]
    held = set(build_partition(list(range(10)), held_out_frac=0.4, seed=0)["held_out"])
    got_held = select_eval_specs(specs, "held_out", exclude={"d0": "x"})
    assert {s.task_id for s in got_held} == held  # exclusion never changes the fixed partition
    got_all = select_eval_specs(specs, "all", exclude={"d0": "same data as a val task"})
    assert [s.name for s in got_all] == [f"d{i}" for i in range(1, 10)]
    assert all(s.pool == "all" for s in got_all)


def test_runner_guards_the_all_pool_like_held_out():
    import pytest

    from tabzz.eval.tabarena.runner import run_tabarena

    with pytest.raises(PermissionError):
        run_tabarena(None, [], None, None, pool="all", allow_held_out=False)
