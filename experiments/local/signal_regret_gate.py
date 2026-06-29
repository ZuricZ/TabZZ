"""Signal-regret gate — does decoupled signal regret give a non-degenerate tilt?

From-scratch decoupled model + privileged prior + signal-regret tilt. Unlike the
GBDT-regret gate (degenerate on the synthetic prior: excess≈0, ESS≈1), signal
regret scores the model's signal head against the true f_τ, so it stays graded
and positive. Reports per-step excess / ESS / mean informativeness I(D).

Run:
    conda run -n tabzz python -m experiments.local.signal_regret_gate --device cuda --steps 30
"""

import argparse
import sys
import time

import torch

from tabzz.adapters.tabicl_model import TabICLModel
from tabzz.config.base import LearnableHPConfig, ModelConfig, PriorConfig, TiltConfig
from tabzz.eval.informativeness import signal_informativeness
from tabzz.losses.decoupled import DecoupledLoss
from tabzz.losses.signal_crps import SignalCRPS
from tabzz.priors.baselines import SignalRegretBaseline
from tabzz.priors.learnable_hp_prior import LearnableHPPrior
from tabzz.priors.tilted_prior import TiltedPrior
from tabzz.training.scheme import AlternatingScheme
from tabzz.utils.seed import set_seed

_T0 = time.perf_counter()


def log(msg=""):
    print(f"[t+{time.perf_counter() - _T0:6.1f}s] {msg}", flush=True)


def main():
    p = argparse.ArgumentParser(description="Decoupled signal-regret gate")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--num-quantiles", type=int, default=99)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--mc-samples", type=int, default=16)
    p.add_argument("--max-seconds", type=float, default=900.0)
    args = p.parse_args()
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    set_seed(args.seed)

    mcfg = ModelConfig.tiny()
    mcfg.task = "regression"
    mcfg.num_quantiles = args.num_quantiles
    mcfg.decoupled_head = True
    model = TabICLModel(mcfg, device=args.device)

    prior = LearnableHPPrior(
        cfg=LearnableHPConfig(),
        prior_cfg=PriorConfig(
            task="regression",
            batch_size=args.batch_size,
            max_seq_len=args.seq_len,
            privileged=True,
            privileged_mc_samples=args.mc_samples,
        ),
        device=args.device,
    )
    sig_loss = SignalCRPS(num_quantiles=args.num_quantiles)
    baseline = SignalRegretBaseline(sig_loss)
    tilted = TiltedPrior(prior, model, baseline, sig_loss, beta=1.0)
    train_loss = DecoupledLoss(num_quantiles=args.num_quantiles)

    theta_opt = torch.optim.AdamW(model.trainable_parameters(), lr=1e-3)
    phi_opt = torch.optim.SGD(prior.parameters(), lr=1e-2)
    tilt_cfg = TiltConfig(
        beta=1.0,
        beta_mode="ess",
        ess_target_frac=0.5,
        stop_grad=True,
        reference_refresh_every=1,
    )
    scheme = AlternatingScheme(
        model,
        tilted,
        train_loss,
        theta_opt,
        tilt_cfg,
        grad_clip=1.0,
        phi_optimizer=phi_opt,
        guard_cfg=LearnableHPConfig(),
    )

    print("=" * 64)
    print("Decoupled signal-regret gate (from scratch)")
    print(f"seq_len={args.seq_len} steps={args.steps} m={args.num_quantiles} device={args.device}")
    print("=" * 64)

    g = torch.Generator().manual_seed(args.seed)
    for s in range(args.steps):
        m = scheme.step(g)
        if s % 5 == 0 or s == args.steps - 1:
            # Per-channel CRPS on a fresh tilted batch, plus the decisive diagnostic:
            # tilt-WEIGHTED I(D) vs unweighted. If weighted > unweighted, signal
            # regret is concentrating on learnable-signal datasets (epistemic
            # selection) rather than parking on noise.
            with torch.no_grad():
                wb = tilted.sample(prior.batch_size, generator=g)
                model.eval()
                ch = train_loss.components(model.forward_train(wb.batch), wb.batch)
                model.train()
            obs, sig, noi = (float(ch[k].mean()) for k in ("obs", "signal", "noise"))
            iod = signal_informativeness(wb.batch)
            finite = ~torch.isnan(iod)
            if bool(finite.any()):
                iu = float(iod[finite].mean())
                w = wb.weights[finite].clamp(min=0.0).cpu()
                w = w / w.sum() if float(w.sum()) > 0 else torch.full_like(w, 1.0 / len(w))
                iw = float((w * iod[finite]).sum())
            else:
                iu = iw = float("nan")
            log(
                f"step {s + 1}/{args.steps}  excess={m['mean_excess']:.4f}  beta={m['beta']:.2f}  "
                f"ess={m['ess_frac']:.3f}  obs={obs:.3f}  sig={sig:.3f}  noi={noi:.3f}  "
                f"I(D)u={iu:+.3f}  I(D)w={iw:+.3f}"
            )
        if time.perf_counter() - _T0 > args.max_seconds:
            log("*** ABORTED — over budget ***")
            sys.exit(2)


if __name__ == "__main__":
    main()
