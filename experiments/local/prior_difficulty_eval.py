"""Does a *harder* synthetic prior create a tilted region (GBDT beats v2)?

The default prior is mostly MLP-SCM + small datasets — the regime where the
in-context model wins. This sweeps generator type (MLP vs Tree vs mix), dataset
size, and feature count, scoring the real TabICL v2 vs the CatBoost reference.
Positive regret (real_v2 - catboost > 0) = the tilted region. Tree-generated,
long, high-dimensional datasets are GBDTs' home turf — the place most likely to
flip the regret positive.

Run:
    conda run -n tabzz python -m experiments.local.prior_difficulty_eval --device cuda
"""

import argparse
import sys
import time

import torch

from tabzz.adapters.scm_factory import generate_scm_dataset
from tabzz.adapters.tabicl_regressor import RealTabICLRegressor
from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.losses.crps import CRPSLoss
from tabzz.priors.baselines import RegretBaseline
from tabzz.utils.seed import set_seed

# (label, prior_type, seq_len, num_features). Tree + increasing size is the
# GBDT-favourable progression; f30 high-dim is far slower (CatBoost MultiQuantile
# on wide data) so it is left out of the default proper run.
CONFIGS = [
    ("mlp   256 f8", "mlp_scm", 256, 8),
    ("tree  256 f8", "tree_scm", 256, 8),
    ("tree  512 f8", "tree_scm", 512, 8),
    ("tree 1024 f8", "tree_scm", 1024, 8),
    ("tree 2048 f8", "tree_scm", 2048, 8),
]
_MIX = {"mlp_scm": (1.0, 0.0), "tree_scm": (0.0, 1.0), "mix_scm": (0.7, 0.3)}


def make_batch(kind, seq_len, num_features, B):
    train_size = max(8, int(seq_len * 0.5))
    mf = max(num_features, 8)
    Xs, ys, ds = [], [], []
    for _ in range(B):
        X, y, d = generate_scm_dataset(
            hp_dict={},
            seq_len=seq_len,
            num_features=num_features,
            train_size=train_size,
            max_features=mf,
            max_classes=10,
            device="cpu",
            task="regression",
            allow_tree=True,
            mix_probas=_MIX[kind],
        )
        Xs.append(X)
        ys.append(y)
        ds.append(d)
    return SyntheticBatch(
        X=torch.stack(Xs),
        y=torch.stack(ys),
        d=torch.stack(ds),
        seq_lens=torch.full((B,), seq_len, dtype=torch.long),
        train_sizes=torch.full((B,), train_size, dtype=torch.long),
        task="regression",
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--n-datasets", type=int, default=6)
    args = p.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    t_start = time.perf_counter()

    def log(m):
        print(f"[t+{time.perf_counter() - t_start:6.1f}s] {m}", flush=True)

    loss_fn = CRPSLoss(num_quantiles=999)
    # Lighter CatBoost for the larger datasets so the sweep stays bounded.
    catboost = RegretBaseline(loss_fn, num_quantiles=999, iterations=150, num_ref_quantiles=31)
    log("Loading real tabicl-regressor-v2 …")
    real = RealTabICLRegressor(device=args.device, n_estimators=2)
    log("Model ready.")

    print(
        f"\n{'config':>14} {'real_v2':>9} {'catboost':>9} {'regret':>9} "
        f"{'reg_max':>8} {'tilted%':>8} {'sec':>6}"
    )
    B = 2
    for label, kind, sl, nf in CONFIGS:
        t0 = time.perf_counter()
        set_seed(0)
        r_all, c_all = [], []
        for b in range(args.n_datasets // B):
            batch = make_batch(kind, sl, nf, B)
            r_all.append(real.crps(batch))
            c_all.append(catboost(batch))
            log(f"  {label}  batch {b + 1}/{args.n_datasets // B}")
        r = torch.cat(r_all)
        c = torch.cat(c_all)
        regret = r - c
        tilted = float((regret > 0.01).float().mean()) * 100
        print(
            f"{label:>14} {r.mean():>9.3f} {c.mean():>9.3f} {regret.mean():>+9.3f} "
            f"{regret.max():>+8.3f} {tilted:>7.0f}% {time.perf_counter() - t0:>6.0f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
