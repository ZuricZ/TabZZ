"""Run a paper1 experiment by config name.

Usage::

    python experiments/paper1/run_experiment.py headline --device cpu
    python experiments/paper1/run_experiment.py headline_tiny --device cpu
    python experiments/paper1/run_experiment.py headline --seed 1 --device cuda

"""

import argparse
import sys


def main() -> None:
    """Parse arguments and run (or describe) the selected experiment config.

    Reads the named config from ``experiments.paper1.configs.CONFIGS``, prints
    a summary, and exits.  Full training-loop wiring is a Phase 2 follow-up;
    this entry point validates config resolution and is used by ``smoke_all.sh``.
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

    print(f"Running experiment: {cfg.name}")
    print(f"  prior={cfg.prior}, reward={cfg.reward}, loss={cfg.loss}")
    print(f"  update={cfg.update}, anchor={cfg.anchor}, seeds={cfg.seeds}")
    print(f"  seed (active)={seed}, device={args.device}")
    print(f"  model embed_dim={cfg.model_cfg.embed_dim}")
    if cfg.round_cfg is not None:
        print(
            f"  round_cfg: rounds={cfg.round_cfg.rounds}, "
            f"steps_per_round={cfg.round_cfg.steps_per_round}, "
            f"gamma={cfg.round_cfg.gamma}"
        )
    if cfg.tilt_cfg is not None:
        print(
            f"  tilt_cfg: baseline={cfg.tilt_cfg.baseline}, "
            f"beta={cfg.tilt_cfg.beta}"
        )
    # Full training loop wiring is Phase 2 C8 follow-up; print config and exit cleanly.
    print("Config loaded successfully. Full training loop wiring: Phase 2 follow-up.")


if __name__ == "__main__":
    main()
