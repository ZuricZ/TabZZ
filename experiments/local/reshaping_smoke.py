# experiments/local/reshaping_smoke.py
"""Local wire-check for the reshaping ablation.

Trains reshaping_on_tiny (phi live) and reshaping_off_tiny (phi frozen) on CPU,
parses the final kl_phi from each run, and asserts phi moves only when on. Then
loads each saved checkpoint and runs one forward via LoadedCheckpointPredictor.
Requires the GBDT reference (catboost or the HistGBR fallback) for reward=regret.
"""

import re
import subprocess
import sys
from pathlib import Path

import numpy as np

CKPT = Path("runs/paper1/checkpoints")
PY = sys.executable


def _train(name: str, out: Path) -> float:
    r = subprocess.run(
        [PY, "-m", "experiments.paper1.run_experiment", name, "--device", "cpu", "--out", str(out)],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise SystemExit(f"{name} failed:\n{r.stderr[-2000:]}")
    kls = re.findall(r"kl[_ ]?phi[=:]?\s*([0-9.]+)", r.stdout + r.stderr, re.I)
    return float(kls[-1]) if kls else 0.0


def _forward(name: str, ckpt: Path) -> None:
    from experiments.paper1.configs import CONFIGS
    from tabzz.eval.tabarena import (
        LoadedCheckpointPredictor,
        batch_from_split,
        build_partition,
        default_source,
        preprocess_split,
    )

    cfg = CONFIGS[name].model_cfg
    pred = LoadedCheckpointPredictor(cfg, str(ckpt), device="cpu")
    src = default_source()
    held = build_partition(
        [s.task_id for s in src.list_regression_tasks()], held_out_frac=0.4, seed=0
    )["held_out"]
    data = src.load_task(held[0])
    idx = np.random.default_rng(0).permutation(data.X.shape[0])[:200]
    tr, te = np.sort(idx[:150]), np.sort(idx[150:])
    X, y, _ = preprocess_split(data.X, data.y, data.categorical_mask, tr)
    q = pred.predict(X, y, split=None, test_batch=batch_from_split(X, y, tr, te, device="cpu"))
    assert np.isfinite(q).all(), f"{name}: non-finite quantiles"


def main() -> None:
    CKPT.mkdir(parents=True, exist_ok=True)
    kl = {}
    for name in ("reshaping_on_tiny", "reshaping_off_tiny"):
        out = CKPT / f"{name}.pt"
        kl[name] = _train(name, out)
        _forward(name, out)
        print(f"  {name}: final kl_phi = {kl[name]:.4f}")
    assert kl["reshaping_off_tiny"] < 1e-4, "phi moved with phi_lr=0 (control broken)"
    assert kl["reshaping_on_tiny"] > kl["reshaping_off_tiny"], "phi did not move when on"
    print("SMOKE OK: phi moves on `on`, frozen on `off`; train->save->load->forward runs")


if __name__ == "__main__":
    main()
