import csv

from tabzz.eval.tabarena import format_summary, summarize, to_csv
from tabzz.eval.tabarena.runner import RunResult, SplitRecord


def _result():
    recs = [
        SplitRecord(1, 0, 0, 10, crps=0.5, rmse=0.7, ref_crps=0.6, regret=-0.1, crossing_rate=0.0),
        SplitRecord(1, 0, 1, 10, crps=0.8, rmse=0.9, ref_crps=0.6, regret=0.2, crossing_rate=0.0),
        SplitRecord(2, 0, 0, 20, crps=0.4, rmse=0.5, ref_crps=0.5, regret=-0.1, crossing_rate=0.0),
    ]
    return RunResult(pool="dev", mode="in_context", records=recs)


def test_summarize():
    s = summarize(_result())
    assert s["n_splits"] == 3
    assert s["n_tasks"] == 2
    assert abs(s["mean_crps"] - (0.5 + 0.8 + 0.4) / 3) < 1e-9
    assert abs(s["tilted_frac"] - 1 / 3) < 1e-9
    assert abs(s["win_rate_vs_ref"] - 2 / 3) < 1e-9


def test_summarize_empty():
    s = summarize(RunResult(pool="dev", mode="in_context"))
    assert s == {"n_splits": 0, "n_tasks": 0}


def test_to_csv(tmp_path):
    path = tmp_path / "out.csv"
    to_csv(_result(), str(path))
    with open(path) as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3
    assert rows[0]["task_id"] == "1"


def test_format_summary_string():
    text = format_summary(_result())
    assert "TabArena regression" in text
    assert "mean_crps" in text
