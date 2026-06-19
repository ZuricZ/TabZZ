"""Real TabICL v2 vs CatBoost: where is the tilted region?

Loads the real pretrained tabicl-regressor-v2 checkpoint (downloaded from HF on
first run) and, across a sweep of synthetic dataset sizes, compares its CRPS to
the CatBoost reference. Positive regret (real_v2 - catboost > 0) marks the tilted
region — datasets where the SOTA model loses to a GBDT and the tilt should focus.

Run:
    conda run -n tabzz python -m experiments.local.real_checkpoint_eval \
        --device cuda --seq-lens 64,128,256,512 --n-datasets 8
"""
import argparse
import sys
import time

import numpy as np
import torch

from tabzz.config.base import PriorConfig
from tabzz.adapters.tabicl_prior import TabICLPrior
from tabzz.adapters.tabicl_regressor import RealTabICLRegressor
from tabzz.losses.crps import CRPSLoss
from tabzz.priors.baselines import RegretBaseline
from tabzz.utils.seed import set_seed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--seq-lens", default="64,128,256,512")
    p.add_argument("--n-datasets", type=int, default=8)
    p.add_argument("--n-estimators", type=int, default=2)
    args = p.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    seq_lens = [int(s) for s in args.seq_lens.split(",")]
    loss_fn = CRPSLoss(num_quantiles=999)
    catboost = RegretBaseline(loss_fn, num_quantiles=999)
    print("Loading real tabicl-regressor-v2 (downloads on first run) …", flush=True)
    real = RealTabICLRegressor(device=args.device, n_estimators=args.n_estimators)

    print(f"\n{'seq_len':>8} {'real_v2':>9} {'catboost':>9} {'regret':>9} {'tilted%':>8} {'sec':>6}")
    for sl in seq_lens:
        t0 = time.perf_counter()
        set_seed(0)
        prior = TabICLPrior(
            PriorConfig(task="regression", batch_size=2, max_features=8, max_seq_len=sl),
            device=args.device,
        )
        g = torch.Generator().manual_seed(123)
        r_all, c_all = [], []
        for _ in range(args.n_datasets // 2):
            batch = prior.sample(2, generator=g)
            r_all.append(real.crps(batch))
            c_all.append(catboost(batch))
        r = torch.cat(r_all)
        c = torch.cat(c_all)
        regret = (r - c)
        tilted_frac = float((regret > 0.01).float().mean()) * 100
        print(f"{sl:>8} {r.mean():>9.3f} {c.mean():>9.3f} {regret.mean():>+9.3f} "
              f"{tilted_frac:>7.0f}% {time.perf_counter()-t0:>6.0f}", flush=True)


if __name__ == "__main__":
    main()
