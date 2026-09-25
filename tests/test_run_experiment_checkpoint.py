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
