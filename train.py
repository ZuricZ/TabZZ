"""TabZZ training entry point.

Usage:
    # Base D1 (fixed HP prior):
    python train.py --steps 1000

    # D1 + Learnable HP prior:
    python train.py --mode learnable --steps 1000

    # Full run on GPU with checkpointing:
    python train.py --mode learnable --steps 50000 --device cuda --log-every 100 --checkpoint runs/exp1.pt
"""
import argparse
import sys

import torch

from tabzz.adapters.tabicl_model import TabICLModel
from tabzz.config.base import (
    LearnableHPConfig,
    ModelConfig,
    PriorConfig,
    TiltConfig,
)
from tabzz.losses.nll import NLLLoss
from tabzz.priors.baselines import ProgressBaseline
from tabzz.priors.tilted_prior import TiltedPrior
from tabzz.training.scheme import AlternatingScheme
from tabzz.utils.checkpoint import save_checkpoint


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="tabzz-train",
        description="Train TabZZ Direction 1 (adversarial prior refinement).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--mode", choices=["base", "learnable"], default="base",
                   help="'base' = fixed TabICLPrior; 'learnable' = LearnableHPPrior with phi updates")
    p.add_argument("--steps", type=int, default=1000, help="Number of training steps")
    p.add_argument("--device", default="auto",
                   help="Torch device: 'cpu', 'cuda', or 'auto' (picks cuda if available)")
    p.add_argument("--seed", type=int, default=42, help="RNG seed")
    p.add_argument("--lr", type=float, default=1e-4, help="Theta (model) learning rate")
    p.add_argument("--phi-lr", type=float, default=1e-3,
                   help="Phi (prior) learning rate [learnable mode only]")
    p.add_argument("--beta", type=float, default=1.0, help="SNIS inverse temperature")
    p.add_argument("--batch-size", type=int, default=None,
                   help="Override PriorConfig batch_size")
    p.add_argument("--tiny", action="store_true",
                   help="Use ModelConfig.tiny() — required for local GPU with 4 GB VRAM")
    p.add_argument("--n-jobs", type=int, default=1,
                   help="joblib workers for MLPSCM generation. >1 gives speedup on Linux "
                        "(loky/fork); no benefit on Windows (spawn overhead). "
                        "Forced to 1 when reparam=True.")
    p.add_argument("--log-every", type=int, default=100, help="Print metrics every N steps")
    p.add_argument("--checkpoint", default=None,
                   help="Path to save checkpoint (saved every --log-every steps)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    device = (
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else args.device
    )
    print(f"device={device}  mode={args.mode}  steps={args.steps}  seed={args.seed}")

    prior_cfg = PriorConfig(**({"batch_size": args.batch_size} if args.batch_size else {}))
    model_cfg = ModelConfig.tiny() if args.tiny else ModelConfig()
    loss_fn = NLLLoss()
    baseline = ProgressBaseline()

    model = TabICLModel(model_cfg, device=device)
    theta_opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    phi_opt = None

    if args.mode == "base":
        from tabzz.adapters.tabicl_prior import TabICLPrior
        prior = TabICLPrior(prior_cfg, device=device)
    else:
        from tabzz.priors.learnable_hp_prior import LearnableHPPrior
        hp_cfg = LearnableHPConfig(phi_lr=args.phi_lr, n_jobs=args.n_jobs)
        prior = LearnableHPPrior(hp_cfg, prior_cfg, device=device)
        phi_opt = torch.optim.AdamW(prior.parameters(), lr=args.phi_lr)

    tilted = TiltedPrior(
        base=prior, model=model, baseline=baseline, loss_fn=loss_fn, beta=args.beta
    )
    scheme = AlternatingScheme(
        model=model,
        tilted_prior=tilted,
        loss_fn=loss_fn,
        optimizer=theta_opt,
        tilt_cfg=TiltConfig(),
        phi_optimizer=phi_opt,
        guard_cfg=LearnableHPConfig() if args.mode == "learnable" else None,
    )

    g = torch.Generator().manual_seed(args.seed)
    for step in range(1, args.steps + 1):
        metrics = scheme.step(g)
        if step % args.log_every == 0:
            parts = [f"step={step:>6}"]
            parts += [f"{k}={v:.4f}" for k, v in metrics.items()]
            print("  ".join(parts))
            if args.checkpoint:
                save_checkpoint(model.module, theta_opt, step, metrics["loss"], args.checkpoint)

    print("done.")


if __name__ == "__main__":
    main(sys.argv[1:])
