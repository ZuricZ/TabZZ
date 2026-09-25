"""M9: a mismatched pair (e.g. differing task_id sets between CSVs) must not
crash the whole comparison — it should be skipped with a printed message,
and the remaining pairs still get processed."""

import sys

import pandas as pd

from experiments.local import compare_tilt_uniform as ctu


def _frame(task_ids, fold=0, crps=0.5):
    return pd.DataFrame(
        [{"task_id": t, "repeat": 0, "fold": fold, "crps": crps + 0.01 * t} for t in task_ids]
    )


def test_main_skips_mismatched_pair_and_continues(monkeypatch, capsys):
    frames = {
        # Mismatched key sets -> paired_task_level raises ValueError.
        "tabpfn_real_tilt": _frame([1, 2]),
        "tabpfn_real_uniform": _frame([1, 3]),
        # Matched -> should succeed and print a result.
        "tabpfn_synth_tilt": _frame([10, 11], crps=0.6),
        "tabpfn_synth_uniform": _frame([10, 11], crps=0.5),
    }

    monkeypatch.setattr(ctu, "_load", lambda tag: frames[tag])
    monkeypatch.setattr(
        "tabzz.eval.slices.load_slice", lambda path: {"folds": [], "task_ids": []}
    )
    monkeypatch.setattr(sys, "argv", ["compare_tilt_uniform.py", "--slice", "dummy.json"])

    ctu.main()  # must not raise, despite the first pair's mismatch

    out = capsys.readouterr().out
    assert "tabpfn_real_tilt" in out and "tabpfn_real_uniform" in out
    assert "[A] tabpfn_synth_tilt - tabpfn_synth_uniform" in out
