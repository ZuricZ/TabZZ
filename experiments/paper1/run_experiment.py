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
        A Prior instance (TabICLPrior or LearnableHPPrior).
    """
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
    for step in range(cfg.training_cfg.max_steps):
        metrics = scheme.step(generator=g)
        if step % cfg.training_cfg.eval_every == 0:
            print(
                f"  step={step:5d}  loss={metrics['loss']:.4f}"
                f"  excess={metrics['mean_excess']:.4f}"
                f"  beta={metrics['beta']:.3f}"
                f"  ess={metrics['ess_frac']:.3f}"
            )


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
    for rnd in range(rc.rounds):
        metrics = scheme.run_round(g)
        print(
            f"  round={rnd:3d}  loss={metrics['loss']:.4f}"
            f"  excess={metrics['mean_excess']:.4f}"
            f"  beta={metrics['beta']:.3f}"
            f"  ess={metrics['ess_frac']:.3f}"
        )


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
        "--refresh-every",
        type=int,
        default=None,
        help="Override TiltConfig.reference_refresh_every for saddle configs: "
        "recompute the (expensive CatBoost) regret reference every N theta "
        "steps and reuse it in between, instead of every step. No effect on "
        "round configs (frozen-regret scheme already amortizes per round).",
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
        _run_saddle(cfg, model, prior, loss_fn, baseline, device, seed)
    elif cfg.update == "round":
        _run_round(cfg, model, prior, loss_fn, baseline, device, seed)
    else:
        print(f"Unknown update scheme: {cfg.update}", file=sys.stderr)
        sys.exit(1)

    print("Done.")


if __name__ == "__main__":
    main()
