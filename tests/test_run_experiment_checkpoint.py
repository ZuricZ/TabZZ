import subprocess
import sys

import pytest


def test_invalid_refresh_every_cli_override_is_rejected_before_training():
    """M4: CLI overrides land on cfg.scheme_cfg after construction, bypassing
    the dataclass's own __post_init__ validation. Re-running __post_init__
    after applying overrides must catch an invalid --refresh-every before any
    training happens (a bad value should not surface as a confusing IndexError
    from an empty batch queue partway through training)."""
    r = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.paper1.run_experiment",
            "headline_tiny",
            "--device",
            "cpu",
            "--refresh-every",
            "0",
        ],
        capture_output=True,
        text=True,
    )
    assert r.returncode != 0
    assert "reward_refresh_every" in r.stderr


@pytest.mark.slow
def test_uniform_control_tiny_saves_loadable_checkpoint(tmp_path):
    out = tmp_path / "ckpt.pt"
    r = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.paper1.run_experiment",
            "uniform_control_tiny",
            "--device",
            "cpu",
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    assert out.exists()
    import torch

    ckpt = torch.load(out, map_location="cpu", weights_only=True)
    assert "model_state_dict" in ckpt and "optimizer_state_dict" in ckpt


def test_stop_flag_force_exits_when_the_run_is_stuck(monkeypatch):
    """SIGTERM sets the flag; if no boundary is reached within the grace period, exit 143."""
    import threading

    from experiments.paper1 import run_experiment as rx

    exited = threading.Event()
    codes = []
    monkeypatch.setattr(rx.os, "_exit", lambda code: (codes.append(code), exited.set()))
    flag = rx._StopFlag(grace_s=0.05)
    flag(15, None)
    assert flag.set
    assert exited.wait(2.0) and codes == [143]


def test_stop_flag_second_signal_exits_immediately(monkeypatch):
    from experiments.paper1 import run_experiment as rx

    codes = []
    monkeypatch.setattr(rx.os, "_exit", codes.append)
    flag = rx._StopFlag(grace_s=60)
    flag(15, None)
    flag(15, None)
    assert codes == [143]
    flag.cancel()
