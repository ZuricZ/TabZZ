"""L3 pretraining ablation — base / D1 / D2 / D1xD2, from scratch.

Post-training a competent checkpoint has ~0 regret on the prior (it owns it).
Pretraining FROM SCRATCH keeps the regret-vs-GBDT signal alive, so this is where
the tilt can bite. We run a 2x2 ablation rather than a brittle GO/NO-GO:

    D1 (adversarial prior): LearnableHPPrior + AlternatingScheme, ESS tilt,
                            CatBoost regret reward.   off = uniform prior (beta=0)
    D2 (non-crossing head): monotone quantile head.   off = TabICL's independent
                            decoder (crossing possible)

    base = D1- D2-   |   D1 = D1+ D2-   |   D2 = D1- D2+   |   D1xD2 = D1+ D2+

All cells use CRPS (D1xD2 composition is valid because CRPS is strictly proper).
AlternatingScheme uses reference_refresh_every=n (n theta steps per CatBoost
recompute). Reports CRPS (overall / tilted / bulk, nan-safe) and crossing rate
per cell so we can SEE each direction's contribution and what to improve.
"""

import argparse
import sys
import time

import numpy as np
import torch

from experiments.local.l2_gate import _eval_crps, _eval_regret
from tabzz.adapters.tabicl_model import TabICLModel
from tabzz.config.base import LearnableHPConfig, ModelConfig, PriorConfig, TiltConfig
from tabzz.eval.metrics import crossing_rate
from tabzz.losses.registry import make_loss
from tabzz.priors.baselines import ProgressBaseline, make_baseline
from tabzz.priors.learnable_hp_prior import LearnableHPPrior
from tabzz.priors.tilted_prior import TiltedPrior
from tabzz.training.scheme import AlternatingScheme
from tabzz.utils.seed import set_seed

_T0 = time.perf_counter()


def log(msg=""):
    print(f"[t+{time.perf_counter() - _T0:6.1f}s] {msg}", flush=True)


# (label, monotone_head (D2), learn_phi (D1))
CELLS = [
    ("base  D1- D2-", False, False),
    ("D1    D1+ D2-", False, True),
    ("D2    D1- D2+", True, False),
    ("D1xD2 D1+ D2+", True, True),
]


def _build(device, seq_len, monotone, learn_phi, num_quantiles=999):
    mcfg = ModelConfig.tiny()
    mcfg.task = "regression"
    mcfg.lora_rank = 0
    mcfg.monotone_head = monotone
    model = TabICLModel(mcfg, device=device)
    prior = LearnableHPPrior(
        cfg=LearnableHPConfig(),
        prior_cfg=PriorConfig(task="regression", batch_size=2, max_seq_len=seq_len),
        device=device,
    )
    loss_fn = make_loss("crps", num_quantiles=mcfg.num_quantiles)
    # Only the adversarial cells need the (expensive CatBoost) regret reward; the
    # uniform cells (beta=0) never use it, so give them a cheap baseline.
    baseline = make_baseline("regret", loss_fn) if learn_phi else ProgressBaseline()
    return model, prior, loss_fn, baseline


def _train(model, prior, loss_fn, baseline, steps, refresh_n, learn_phi, ess_target, seed, label):
    tilted = TiltedPrior(prior, model, baseline, loss_fn, beta=1.0)
    theta_opt = torch.optim.AdamW(model.trainable_parameters(), lr=1e-3)
    phi_opt = torch.optim.SGD(prior.parameters(), lr=1e-2) if learn_phi else None
    tilt_cfg = TiltConfig(
        beta=(1.0 if learn_phi else 0.0),
        beta_mode=("ess" if learn_phi else "fixed"),
        ess_target_frac=ess_target,
        reference_refresh_every=refresh_n,
        phi_steps_per_theta_step=1,
    )
    guard = LearnableHPConfig() if learn_phi else None
    scheme = AlternatingScheme(
        model,
        tilted,
        loss_fn,
        theta_opt,
        tilt_cfg,
        grad_clip=1.0,
        phi_optimizer=phi_opt,
        guard_cfg=guard,
    )
    g = torch.Generator().manual_seed(seed)
    for s in range(steps):
        m = scheme.step(g)
        if s % refresh_n == 0 or s == steps - 1:
            log(
                f"  [{label}] step {s + 1}/{steps}  loss={m['loss']:.4f}  "
                f"excess={m['mean_excess']:.4f}  beta={m['beta']:.2f}  "
                f"ess={m['ess_frac']:.3f}  kl={m['kl_phi']:.3f}"
            )


def _eval_crossing(model, prior, n_batches, seed):
    g = torch.Generator().manual_seed(seed)
    model.eval()
    rates = []
    with torch.no_grad():
        for _ in range(n_batches):
            logits = model.forward_train(prior.sample(prior.batch_size, generator=g))
            rates.append(float(crossing_rate(logits)))
    return float(np.mean(rates))


def _mmean(x, m):
    return x[m].mean().item() if bool(m.any()) else float("nan")


def _f(v):
    return " n/a  " if v != v else f"{v:.4f}"


def main():
    p = argparse.ArgumentParser(description="L3 pretraining ablation (base/D1/D2/D1xD2)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--refresh-n", type=int, default=8)
    p.add_argument("--ess-target", type=float, default=0.5)
    p.add_argument("--eval-batches", type=int, default=4)
    p.add_argument("--max-seconds", type=float, default=1200.0)
    args = p.parse_args()
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    seed = args.seed

    print("=" * 64)
    print("L3 pretraining ablation: base / D1 / D2 / D1xD2 (from scratch)")
    print(
        f"seq_len={args.seq_len} steps={args.steps} refresh_n={args.refresh_n} device={args.device}"
    )
    print("=" * 64)

    trained = {}  # label -> (model, prior, loss_fn, baseline)
    for label, monotone, learn_phi in CELLS:
        log(f"[{label}] training …")
        set_seed(seed)
        model, prior, loss_fn, baseline = _build(args.device, args.seq_len, monotone, learn_phi)
        _train(
            model,
            prior,
            loss_fn,
            baseline,
            args.steps,
            args.refresh_n,
            learn_phi,
            args.ess_target,
            seed,
            label,
        )
        trained[label] = (model, prior, loss_fn, baseline)
        if time.perf_counter() - _T0 > args.max_seconds:
            log("*** ABORTED — over budget ***")
            sys.exit(2)

    # Tilted mask from the base cell's CatBoost regret on a fixed holdout.
    log("[eval] computing tilted-region mask from base cell …")
    bmodel, bprior, bloss, _ = trained["base  D1- D2-"]
    cat = make_baseline("regret", bloss)
    base_regret = _eval_regret(bmodel, bprior, bloss, cat, args.eval_batches, seed=seed + 100)
    mask = base_regret > 0.01  # "real" tilted = model genuinely loses to GBDT
    log(
        f"    regret: mean={base_regret.mean():.3f} max={base_regret.max():.3f} "
        f"std={base_regret.std():.3f}  tilted={int(mask.sum())}/{len(mask)}"
    )

    print(f"\n  {'cell':<16}{'overall':>9}{'tilted':>9}{'bulk':>9}{'crossing':>10}")
    rows = {}
    for label, _, _ in CELLS:
        model, prior, loss_fn, _ = trained[label]
        crps = _eval_crps(model, prior, loss_fn, args.eval_batches, seed=seed + 100)
        n = min(len(crps), len(mask))
        c, mk = crps[:n], mask[:n]
        overall = c.mean().item()
        tilt = _mmean(c, mk)
        bulk = _mmean(c, ~mk)
        cross = _eval_crossing(model, prior, args.eval_batches, seed + 200)
        rows[label] = (overall, tilt, bulk, cross)
        print(f"  {label:<16}{_f(overall):>9}{_f(tilt):>9}{_f(bulk):>9}{cross:>10.4f}")

    # Contribution summary (vs base), nan-safe.
    print("\n  Contributions (lower CRPS / lower crossing = better):")
    b = rows["base  D1- D2-"]
    for label in ("D1    D1+ D2-", "D2    D1- D2+", "D1xD2 D1+ D2+"):
        r = rows[label]
        d_overall = r[0] - b[0]
        d_tilt = (r[1] - b[1]) if (r[1] == r[1] and b[1] == b[1]) else float("nan")
        d_cross = r[3] - b[3]
        print(
            f"    {label:<16} dCRPS_overall={d_overall:+.4f}  "
            f"dCRPS_tilted={_f(d_tilt)}  dcrossing={d_cross:+.4f}"
        )


if __name__ == "__main__":
    main()
