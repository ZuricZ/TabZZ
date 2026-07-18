"""Local wire-check: train tiny tilt + uniform on real data, save, load, predict.

Not a credible result — proves RealDataPrior -> TiltedPrior -> RoundBasedScheme
-> save_checkpoint -> LoadedCheckpointPredictor -> forward runs end to end.
Requires the local TabPFN weights cache (see the kaggle-tabpfn-weights-dataset
memory) so the regret_tabpfn reference loads, and openml for the real datasets.

Eval is done in-process with the *matching tiny* model config (the tiny run
trains lora_rank=4; run.py's --loaded-checkpoint is hardcoded to the full
lora_rank=16 and is only for the real Kaggle run). It scores a small held-out
OpenML dataset, subsampled, to stay fast and avoid the BeyondArena HF loader.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

CKPT_DIR = Path("runs/paper1/checkpoints")
PY = sys.executable


def _train(name: str, out: Path) -> None:
    print("+ train", name, flush=True)
    r = subprocess.run(
        [PY, "-m", "experiments.paper1.run_experiment", name, "--device", "cpu", "--out", str(out)],
        text=True,
    )
    if r.returncode != 0:
        raise SystemExit(f"training failed: {name}")


def _eval_one(name: str, ckpt: Path) -> float:
    """Load the tiny checkpoint and score one small held-out OpenML dataset."""
    from experiments.paper1.configs import CONFIGS
    from tabzz.eval.tabarena import (
        LoadedCheckpointPredictor,
        batch_from_split,
        build_partition,
        default_source,
        preprocess_split,
    )
    from tabzz.losses.crps import crps_scorer

    cfg = CONFIGS[name].model_cfg  # exact cfg the tiny run trained (lora_rank=4)
    pred = LoadedCheckpointPredictor(cfg, str(ckpt), device="cpu")

    source = default_source()
    specs = source.list_regression_tasks()
    held = build_partition([s.task_id for s in specs], held_out_frac=0.4, seed=0)["held_out"]
    data = source.load_task(held[0])
    rng = np.random.default_rng(0)
    idx = rng.permutation(data.X.shape[0])[:256]
    n_train = 192
    tr, te = np.sort(idx[:n_train]), np.sort(idx[n_train:])
    X_num, y_std, _ = preprocess_split(data.X, data.y, data.categorical_mask, tr)
    batch = batch_from_split(X_num, y_std, tr, te, device="cpu")
    q = pred.predict(X_num, y_std, split=None, test_batch=batch)
    assert np.isfinite(q).all(), f"{name}: non-finite quantiles"
    tau = np.linspace(0.0, 1.0, cfg.num_quantiles + 2)[1:-1]
    return float(crps_scorer(q, y_std[te], tau).mean())


def main() -> None:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in ("tabpfn_real_tilt_tiny", "tabpfn_real_uniform_tiny"):
        out = CKPT_DIR / f"{name}.pt"
        _train(name, out)
        results[name] = _eval_one(name, out)
        print(f"  {name}: held-out CRPS = {results[name]:.4f}", flush=True)
    print("SMOKE OK (wire-check only; tiny-scale numbers are not meaningful)")


if __name__ == "__main__":
    main()
