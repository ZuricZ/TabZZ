import subprocess
import sys

import pytest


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
