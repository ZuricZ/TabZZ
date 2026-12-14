"""Interval coverage and PIT from predicted quantiles."""

import torch
from torch.distributions import Normal

from tabzz.eval.calibration import calibration_stats
from tabzz.eval.tabarena.runner import RunResult, SplitRecord, to_csv

_TAU = torch.linspace(0.0, 1.0, 1001)[1:-1]


def _q(scale: float, n: int) -> torch.Tensor:
    return (scale * Normal(0.0, 1.0).icdf(_TAU)).expand(n, -1)


def test_calibrated_quantiles_cover_at_nominal_rates():
    torch.manual_seed(0)
    s = calibration_stats(_q(1.0, 20000), torch.randn(20000), _TAU)
    assert abs(s["cov50"] - 0.50) < 0.02
    assert abs(s["cov80"] - 0.80) < 0.02
    assert abs(s["cov95"] - 0.95) < 0.01
    bins = [float(v) for v in s["pit_hist"].split(";")]
    assert len(bins) == 10 and all(abs(b - 0.1) < 0.015 for b in bins)


def test_overconfident_quantiles_undercover():
    torch.manual_seed(0)
    assert calibration_stats(_q(0.5, 5000), torch.randn(5000), _TAU)["cov95"] < 0.8


def test_split_record_csv_has_calibration_columns(tmp_path):
    rec = SplitRecord(
        task_id=1,
        repeat=0,
        fold=0,
        split_type="iid",
        n_train=10,
        n_val=0,
        n_test=5,
        metric="crps",
        crps=0.1,
        rmse=0.2,
        ref_score=0.1,
        regret=0.0,
        crossing_rate=0.0,
        cov50=0.5,
        cov80=0.8,
        cov95=0.95,
        pit_hist="0.1;0.1",
    )
    path = tmp_path / "r.csv"
    to_csv(RunResult(pool="all", mode="in_context", records=[rec]), str(path))
    header = path.read_text().splitlines()[0].split(",")
    assert {"cov50", "cov80", "cov95", "pit_hist"} <= set(header)
