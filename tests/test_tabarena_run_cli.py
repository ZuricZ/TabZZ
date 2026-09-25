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
