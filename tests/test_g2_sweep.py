"""G2 sweep driver: skip-if-done, preemption handling, paired summary (no compute)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.paper1.g2_sweep import Setting, Sweep, summarize


def _fake_runner(calls: list, rc: int = 0):
    def run(cmd: list[str], log: Path) -> int:
        calls.append(cmd)
        if rc == 0:
            Path(cmd[cmd.index("--out") + 1]).write_text("x")
        return rc

    return run


def test_rerun_skips_finished_artifacts(tmp_path: Path):
    calls: list = []
    sweep = Sweep(tmp_path, device="cpu", runner=_fake_runner(calls))
    s = Setting(1e-6, 0.003, 0)
    sweep.reference()
    sweep.setting("g2_uniform_full", s)
    assert len(calls) == 4
    train = calls[2]
    assert train[train.index("--lr") + 1] == "1e-06"
    assert train[train.index("--ckpt-every") + 1] == "200"
    assert "--skip-overlap-check" not in calls[1]  # the G1 eval runs the F19 guard

    sweep.reference()
    sweep.setting("g2_uniform_full", s)
    assert len(calls) == 4


def test_preempted_step_stops_the_sweep_without_marking_done(tmp_path: Path):
    sweep = Sweep(tmp_path, device="cpu", runner=_fake_runner([], rc=143))
    with pytest.raises(SystemExit, match="preempted"):
        sweep.setting("g2_uniform_full", Setting(1e-6, 0.0, 0))
    assert not (tmp_path / "lr1e-06_g0_s0.pt").exists()


def _records(offset: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = [
        dict(
            task_id=t,
            repeat=0,
            fold=f,
            crps=0.3 + 0.01 * t + offset + 1e-3 * rng.normal(),
            seed=seed,
        )
        for t in range(5)
        for f in range(3)
    ]
    return pd.DataFrame(rows)


def test_summary_pass_rule(tmp_path: Path):
    _records(0.0, 0).to_csv(tmp_path / "g1.csv", index=False)
    good, bad = Setting(1e-6, 0.0, 0), Setting(3e-6, 0.0, 0)
    _records(-0.002, 0).to_csv(tmp_path / f"{good.tag}.csv", index=False)
    _records(0.05, 0).to_csv(tmp_path / f"{bad.tag}.csv", index=False)
    out = summarize([good, bad], tmp_path, tmp_path / "g1.csv")
    by_lr = out.set_index("lr")
    assert bool(by_lr.loc[1e-6, "passed"]) and not bool(by_lr.loc[3e-6, "passed"])
    assert (tmp_path / "summary.csv").exists()


def test_summary_selects_on_validation_not_test(tmp_path: Path):
    _records(0.0, 0).to_csv(tmp_path / "g1.csv", index=False)
    a, b = Setting(1e-5, 0.0, 0), Setting(1e-4, 0.0, 0)
    _records(-0.01, 0).to_csv(tmp_path / f"{a.tag}.csv", index=False)  # better on test
    _records(0.0, 0).to_csv(tmp_path / f"{b.tag}.csv", index=False)
    (tmp_path / "logs").mkdir()
    (tmp_path / f"logs/{a.tag}_train.log").write_text(
        "  restored best weights from step 300 (val_loss=0.41000)\n"
    )
    (tmp_path / f"logs/{b.tag}_train.log").write_text(
        "  restored best weights from step 700 (val_loss=0.40000) — early stop\n"
    )
    out = summarize([a, b], tmp_path, tmp_path / "g1.csv").set_index("lr")
    assert out.loc[1e-4, "val_loss"] == 0.4 and out.loc[1e-4, "best_step"] == 700
    assert bool(out.loc[1e-4, "selected"]) and not bool(out.loc[1e-5, "selected"])


def test_summary_without_validation_selects_nothing(tmp_path: Path):
    _records(0.0, 0).to_csv(tmp_path / "g1.csv", index=False)
    s = Setting(1e-6, 0.0, 0)
    _records(0.0, 0).to_csv(tmp_path / f"{s.tag}.csv", index=False)
    out = summarize([s], tmp_path, tmp_path / "g1.csv")
    assert out["val_loss"].isna().all() and not out["selected"].any()


def test_prune_ckpt_deletes_pt_and_state_after_eval(tmp_path: Path):
    calls: list = []
    sweep = Sweep(tmp_path, device="cpu", runner=_fake_runner(calls), prune_ckpt=True)
    s = Setting(1e-6, 0.003, 0)
    # A stray mid-run checkpoint-state file, as training leaves behind.
    (tmp_path / f"{s.tag}.pt.state").write_text("x")

    csv = sweep.setting("g2_uniform_full", s)

    assert csv == tmp_path / f"{s.tag}.csv"
    assert csv.exists()
    assert not (tmp_path / f"{s.tag}.pt").exists()
    assert not (tmp_path / f"{s.tag}.pt.state").exists()
    assert len(calls) == 2


def test_prune_ckpt_skips_training_when_csv_present_but_pt_missing(tmp_path: Path):
    calls: list = []
    sweep = Sweep(tmp_path, device="cpu", runner=_fake_runner(calls), prune_ckpt=True)
    s = Setting(1e-6, 0.003, 0)
    (tmp_path / f"{s.tag}.csv").write_text("x")

    csv = sweep.setting("g2_uniform_full", s)

    assert csv == tmp_path / f"{s.tag}.csv"
    assert calls == []


def test_prune_ckpt_off_keeps_checkpoint(tmp_path: Path):
    calls: list = []
    sweep = Sweep(tmp_path, device="cpu", runner=_fake_runner(calls))
    s = Setting(1e-6, 0.003, 0)

    sweep.setting("g2_uniform_full", s)

    assert (tmp_path / f"{s.tag}.pt").exists()
    assert len(calls) == 2


def test_eval_uses_all_pool_and_passes_train_corpus(tmp_path: Path):
    calls: list = []
    sweep = Sweep(tmp_path, device="cpu", runner=_fake_runner(calls), train_corpus="c.csv")
    sweep.reference()
    ev = calls[1]
    assert ev[ev.index("--pool") + 1] == "all"
    assert ev[ev.index("--train-corpus") + 1] == "c.csv"
