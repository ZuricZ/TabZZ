"""Run a paper1 experiment by config name.

Usage::

    python experiments/paper1/run_experiment.py headline --device cpu
    python experiments/paper1/run_experiment.py headline_tiny --device cpu
    python experiments/paper1/run_experiment.py headline --seed 1 --device cuda

"""

import argparse
import sys

import torch


def _make_prior(cfg, device: str):
    """Construct the base prior from the experiment config.

    Args:
        cfg: ExperimentConfig.
        device: Torch device string.

    Returns:
        A Prior instance (RealDataPrior, LearnableHPPrior, or TabICLPrior).
    """
    if cfg.prior == "real":
        from tabzz.eval.tabarena import build_partition, default_source
        from tabzz.priors.real_data_prior import RealDataPrior

        source = default_source()
        specs = source.list_regression_tasks()
        dev_ids = build_partition([s.task_id for s in specs], held_out_frac=0.4, seed=0)["dev"]
        return RealDataPrior(
            source,
            dev_ids,
            total_rows=cfg.prior_cfg.max_seq_len,
            train_frac=0.7,
            device=device,
            batch_size=cfg.prior_cfg.batch_size,
        )

    from tabzz.adapters.tabicl_prior import TabICLPrior

    prior_cfg = cfg.prior_cfg
    if cfg.prior == "learnable":
        from tabzz.priors.learnable_hp_prior import LearnableHPPrior

        return LearnableHPPrior(
            cfg=cfg.learnable_hp_cfg,
            prior_cfg=prior_cfg,
            device=device,
        )
    return TabICLPrior(prior_cfg, device=device)


def _run(cfg, model, prior, loss_fn, baseline, seed: int):
    """Run the unified TrainingScheme for training_cfg.max_steps steps.

    Args:
        cfg: ExperimentConfig.
        model: TabICLModel.
        prior: Base prior.
        loss_fn: Loss function.
        baseline: Reference floor.
        seed: Seed for the data-stream generator.

    Returns:
        (optimizer, last loss).
    """
    from tabzz.training.scheme import build_scheme

    scheme = build_scheme(
        cfg.scheme_cfg,
        model=model,
        prior=prior,
        loss_fn=loss_fn,
        baseline=baseline,
        lr=cfg.training_cfg.lr,
        grad_clip=cfg.training_cfg.gradient_clipping,
        learnable_hp_cfg=cfg.learnable_hp_cfg,
        max_steps=cfg.training_cfg.max_steps,
        lr_schedule=cfg.training_cfg.lr_schedule,
        warmup_steps=cfg.training_cfg.warmup_steps,
        min_lr_frac=cfg.training_cfg.min_lr_frac,
        decay_frac=cfg.training_cfg.decay_frac,
    )
    g = torch.Generator()
    g.manual_seed(seed)
    metrics = {"loss": float("nan")}
    n = cfg.training_cfg.max_steps
    for step in range(n):
        metrics = scheme.step(g)
        if step % cfg.training_cfg.eval_every == 0 or step == n - 1:
            extra = "".join(
                f"  {k}={v:.4f}" for k, v in metrics.items()
                if k.startswith(("kl_phi", "pi_", "family_beta"))
            )
            print(
                f"  step={step:5d}  loss={metrics['loss']:.4f}  excess={metrics['mean_excess']:.4f}"
                f"  beta={metrics['beta']:.3f}{'(SAT)' if metrics['beta_saturated'] else ''}"
                f"  ess={metrics['ess_frac']:.3f}  valid={metrics['valid_frac']:.2f}"
                f"  anchor={metrics['anchor']:.4g}  lr={metrics['lr']:.3g}{extra}"
            )
    return scheme.optimizer, metrics["loss"]


def main() -> None:
    """Parse arguments, build all components, and run the experiment.

    Reads the named config from ``experiments.paper1.configs.CONFIGS``,
    constructs model / prior / loss / baseline / scheme, and runs training.
    """
    parser = argparse.ArgumentParser(
        description="Run a paper1 experiment.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "config",
        help="Config name from experiments.paper1.configs.CONFIGS",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override seed (uses cfg.seeds[0] when omitted)",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Torch device string",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Path to write the post-trained checkpoint (model+optimizer state).",
    )
    parser.add_argument(
        "--refresh-every",
        type=int,
        default=None,
        help="Override scheme_cfg.reward_refresh_every: recompute the (expensive "
        "CatBoost) regret reference every N theta steps and reuse it in between, "
        "instead of every step.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Override training_cfg.max_steps — cap the run to a feasible step budget.",
    )
    parser.add_argument(
        "--eval-every",
        type=int,
        default=None,
        help="Override training_cfg.eval_every (logging cadence). Align to "
        "--refresh-every so printed steps land on refresh steps (kl_phi is only "
        "recomputed on refresh steps; non-refresh steps log kl_phi=0 by default).",
    )
    parser.add_argument(
        "--phi-lr",
        type=float,
        default=None,
        help="Override learnable_hp_cfg.phi_lr (the φ-player learning rate). "
        "Higher = faster prior reshaping. No effect unless prior='learnable'.",
    )
    parser.add_argument("--lr", type=float, default=None, help="Override training_cfg.lr.")
    parser.add_argument(
        "--gamma", type=float, default=None, help="Override scheme_cfg.gamma (anchor weight)."
    )
    args = parser.parse_args()

    from experiments.paper1.configs import CONFIGS

    if args.config not in CONFIGS:
        print(
            f"Unknown config '{args.config}'. Available: {sorted(CONFIGS)}",
            file=sys.stderr,
        )
        sys.exit(1)

    cfg = CONFIGS[args.config]
    seed = args.seed if args.seed is not None else cfg.seeds[0]
    device = args.device

    from tabzz.utils.seed import set_seed

    set_seed(seed)  # before model construction: from-scratch init and LoRA A must be seeded (F14)

    if args.max_steps is not None:
        cfg.training_cfg.max_steps = args.max_steps
    if args.eval_every is not None:
        cfg.training_cfg.eval_every = args.eval_every
    if args.phi_lr is not None and cfg.learnable_hp_cfg is not None:
        cfg.learnable_hp_cfg.phi_lr = args.phi_lr
    if args.refresh_every is not None:
        cfg.scheme_cfg.reward_refresh_every = args.refresh_every
    if args.lr is not None:
        cfg.training_cfg.lr = args.lr
    if args.gamma is not None:
        cfg.scheme_cfg.gamma = args.gamma
    # CLI overrides set fields directly on the already-constructed dataclass,
    # bypassing its own __post_init__ validation (M4): re-run it so a bad
    # override (e.g. --refresh-every 0) fails fast with a clear message
    # instead of surfacing later as a confusing error mid-training.
    cfg.scheme_cfg.__post_init__()

    print(f"Running experiment: {cfg.name}")
    print(f"  prior={cfg.prior}, reward={cfg.reward}, loss={cfg.loss}")
    print(
        f"  preset={cfg.update}, init={cfg.scheme_cfg.init}, adversary={cfg.scheme_cfg.adversary}, "
        f"anchor={cfg.scheme_cfg.anchor}:{cfg.scheme_cfg.gamma}, seed={seed}, device={device}"
    )

    from tabzz.adapters.tabicl_model import TabICLModel
    from tabzz.losses.registry import make_loss
    from tabzz.priors.baselines import make_baseline

    model = TabICLModel(cfg.model_cfg, device=device)
    prior = _make_prior(cfg, device)
    loss_fn = make_loss(cfg.loss, num_quantiles=cfg.model_cfg.num_quantiles)
    baseline = make_baseline(cfg.reward, loss_fn)

    optimizer, last_loss = _run(cfg, model, prior, loss_fn, baseline, seed)

    if args.out is not None:
        from pathlib import Path

        from tabzz.utils.checkpoint import save_checkpoint

        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        save_checkpoint(model.module, optimizer, epoch=0, loss=float(last_loss), path=args.out)
        print(f"Saved checkpoint to {args.out}")

    print("Done.")


if __name__ == "__main__":
    main()
