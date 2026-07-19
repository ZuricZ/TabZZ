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


def _run_saddle(cfg, model, prior, loss_fn, baseline, device: str, seed: int) -> None:
    """Run AlternatingScheme (D1 adversarial prior refinement).

    Args:
        cfg: ExperimentConfig.
        model: TabICLModel.
        prior: Base prior.
        loss_fn: Loss function.
        baseline: Baseline for regret computation.
        device: Torch device string.
        seed: Random seed.
    """
    from tabzz.priors.tilted_prior import TiltedPrior
    from tabzz.training.scheme import AlternatingScheme
    from tabzz.utils.seed import set_seed

    set_seed(seed)
    tc = cfg.tilt_cfg
    tilted = TiltedPrior(prior, model, baseline, loss_fn, beta=tc.beta)

    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=cfg.training_cfg.lr)
    phi_optimizer = None
    if cfg.prior == "learnable" and cfg.learnable_hp_cfg is not None:
        phi_optimizer = torch.optim.AdamW(prior.parameters(), lr=cfg.learnable_hp_cfg.phi_lr)

    scheme = AlternatingScheme(
        model=model,
        tilted_prior=tilted,
        loss_fn=loss_fn,
        optimizer=optimizer,
        tilt_cfg=tc,
        grad_clip=cfg.training_cfg.gradient_clipping,
        phi_optimizer=phi_optimizer,
        guard_cfg=cfg.learnable_hp_cfg,
    )

    g = torch.Generator()
    g.manual_seed(seed)
    metrics = {"loss": float("nan")}
    for step in range(cfg.training_cfg.max_steps):
        metrics = scheme.step(generator=g)
        last_step = step == cfg.training_cfg.max_steps - 1
        if step % cfg.training_cfg.eval_every == 0 or last_step:
            print(
                f"  step={step:5d}  loss={metrics['loss']:.4f}"
                f"  excess={metrics['mean_excess']:.4f}"
                f"  beta={metrics['beta']:.3f}"
                f"  ess={metrics['ess_frac']:.3f}"
                f"  kl_phi={metrics['kl_phi']:.4f}"
            )
    return optimizer, metrics["loss"]


def _run_round(cfg, model, prior, loss_fn, baseline, device: str, seed: int) -> None:
    """Run RoundBasedScheme (D2 post-training with frozen regret).

    Args:
        cfg: ExperimentConfig.
        model: TabICLModel.
        prior: Base prior.
        loss_fn: Loss function.
        baseline: Baseline for regret computation.
        device: Torch device string.
        seed: Random seed.
    """
    from tabzz.priors.tilted_prior import TiltedPrior
    from tabzz.training.scheme import RoundBasedScheme
    from tabzz.utils.seed import set_seed

    set_seed(seed)
    rc = cfg.round_cfg
    tilted = TiltedPrior(prior, model, baseline, loss_fn, beta=rc.beta)

    # RMSE-regret reference → score the model side of the regret with RMSE too
    # (training still backprops CRPS inside the scheme).
    regret_metric = None
    if getattr(baseline, "metric", "crps") == "rmse":
        from tabzz.losses.rmse import RMSEMetric

        regret_metric = RMSEMetric(num_quantiles=cfg.model_cfg.num_quantiles)

    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=cfg.training_cfg.lr)
    scheme = RoundBasedScheme(
        model=model,
        tilted_prior=tilted,
        loss_fn=loss_fn,
        reference_loss_fn=baseline,
        optimizer=optimizer,
        round_cfg=rc,
        grad_clip=cfg.training_cfg.gradient_clipping,
        regret_metric=regret_metric,
    )

    g = torch.Generator()
    g.manual_seed(seed)
    metrics = {"loss": float("nan")}
    for rnd in range(rc.rounds):
        metrics = scheme.run_round(g)
        print(
            f"  round={rnd:3d}  loss={metrics['loss']:.4f}"
            f"  excess={metrics['mean_excess']:.4f}"
            f"  beta={metrics['beta']:.3f}"
            f"  ess={metrics['ess_frac']:.3f}"
        )
    return optimizer, metrics["loss"]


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
        help="Override TiltConfig.reference_refresh_every for saddle configs: "
        "recompute the (expensive CatBoost) regret reference every N theta "
        "steps and reuse it in between, instead of every step. No effect on "
        "round configs (frozen-regret scheme already amortizes per round).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Override training_cfg.max_steps (saddle) — cap the run to a feasible "
        "step budget. No effect on round configs (which use round_cfg.rounds).",
    )
    parser.add_argument(
        "--eval-every",
        type=int,
        default=None,
        help="Override training_cfg.eval_every (saddle logging cadence). Align to "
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

    if args.max_steps is not None:
        cfg.training_cfg.max_steps = args.max_steps
    if args.eval_every is not None:
        cfg.training_cfg.eval_every = args.eval_every
    if args.phi_lr is not None and cfg.learnable_hp_cfg is not None:
        cfg.learnable_hp_cfg.phi_lr = args.phi_lr

    if args.refresh_every is not None:
        if cfg.tilt_cfg is not None:
            cfg.tilt_cfg.reference_refresh_every = args.refresh_every
        else:
            print(
                "  note: --refresh-every ignored (round config already amortizes "
                "the regret reference once per round).",
                file=sys.stderr,
            )

    print(f"Running experiment: {cfg.name}")
    print(f"  prior={cfg.prior}, reward={cfg.reward}, loss={cfg.loss}")
    print(f"  update={cfg.update}, anchor={cfg.anchor}, seed={seed}, device={device}")
    if cfg.tilt_cfg is not None:
        print(f"  reference_refresh_every={cfg.tilt_cfg.reference_refresh_every}")

    from tabzz.adapters.tabicl_model import TabICLModel
    from tabzz.losses.registry import make_loss
    from tabzz.priors.baselines import make_baseline

    model = TabICLModel(cfg.model_cfg, device=device)
    prior = _make_prior(cfg, device)
    loss_fn = make_loss(cfg.loss, num_quantiles=cfg.model_cfg.num_quantiles)
    baseline = make_baseline(cfg.reward, loss_fn)

    if cfg.update == "saddle":
        optimizer, last_loss = _run_saddle(cfg, model, prior, loss_fn, baseline, device, seed)
    elif cfg.update == "round":
        optimizer, last_loss = _run_round(cfg, model, prior, loss_fn, baseline, device, seed)
    else:
        print(f"Unknown update scheme: {cfg.update}", file=sys.stderr)
        sys.exit(1)

    if args.out is not None:
        from pathlib import Path

        from tabzz.utils.checkpoint import save_checkpoint

        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        save_checkpoint(model.module, optimizer, epoch=0, loss=float(last_loss), path=args.out)
        print(f"Saved checkpoint to {args.out}")

    print("Done.")


if __name__ == "__main__":
    main()
