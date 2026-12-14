"""Run a paper1 experiment by config name.

Usage::

    python experiments/paper1/run_experiment.py headline --device cpu
    python experiments/paper1/run_experiment.py headline_tiny --device cpu
    python experiments/paper1/run_experiment.py headline --seed 1 --device cuda
    # Spot-safe: checkpoint every 200 steps; rerunning the same command resumes.
    python -m experiments.paper1.run_experiment g2_uniform_full --out runs/g2/a.pt --ckpt-every 200

"""

import argparse
import os
import sys
import threading

import torch


def _data_workers(device: str) -> int:
    """Preprocessing worker processes for the real-data prior: 8 on GPU runs, 0 on CPU.

    Batches are identical for any worker count (all randomness stays in-process); on
    GPU runs the serial preprocessing left the GPU idle for ~1 s per step.
    """
    import os

    return min(8, (os.cpu_count() or 2) // 2) if device.startswith("cuda") else 0


_REAL_PRIORS = ("real", "replay", "corpus", "corpus_replay")
_VAL_BATCH = 4
CORPUS_CSV = "experiments/corpus/train_corpus.csv"


def corpus_task_ids(path: str = CORPUS_CSV) -> list[int]:
    """Kept OpenML task ids of the screened, leakage-audited training corpus.

    Args:
        path: ``train_corpus.csv`` written by ``experiments.corpus.finalize_corpus``.

    Returns:
        Task ids with ``keep == True``.
    """
    import pandas as pd

    corpus = pd.read_csv(path)
    return corpus.loc[corpus["keep"], "tid"].astype(int).tolist()


def _real_prior(cfg, device: str):
    """RealDataPrior over the training pool.

    "real"/"replay" draw from the OpenML suite-335 dev tasks; "corpus"/"corpus_replay"
    from the screened corpus in ``CORPUS_CSV``.

    Args:
        cfg: ExperimentConfig.
        device: Torch device string.

    Returns:
        A RealDataPrior.
    """
    from tabzz.eval.tabarena import build_partition, default_source
    from tabzz.priors.real_data_prior import RealDataPrior

    if cfg.prior.startswith("corpus"):
        from tabzz.eval.tabarena.corpus import OpenMLTaskListSource

        ids = corpus_task_ids()
        source = OpenMLTaskListSource(ids)
    else:
        source = default_source()
        specs = source.list_regression_tasks()
        ids = build_partition([s.task_id for s in specs], held_out_frac=0.4, seed=0)["dev"]
    return RealDataPrior(
        source,
        ids,
        total_rows=cfg.prior_cfg.max_seq_len,
        train_frac=0.7,
        device=device,
        batch_size=cfg.prior_cfg.batch_size,
        n_workers=_data_workers(device),
        fast_draw=cfg.prior_cfg.fast_draw,
    )


def _make_prior(cfg, device: str):
    """Construct the base prior from the experiment config.

    Args:
        cfg: ExperimentConfig.
        device: Torch device string.

    Returns:
        A Prior instance (RealDataPrior, ReplayPrior, LearnableHPPrior, TabICLPrior, or
        FamilyMixturePrior over settings-level cells).
    """
    if cfg.prior in _REAL_PRIORS:
        real = _real_prior(cfg, device)
        if not cfg.prior.endswith("replay"):
            return real
        from tabzz.adapters.tabicl_prior import TabICLPrior
        from tabzz.priors.replay_prior import ReplayPrior

        synthetic = TabICLPrior(cfg.prior_cfg, device=device)
        return ReplayPrior(real, synthetic, synthetic_frac=cfg.prior_cfg.synthetic_frac)

    from tabzz.adapters.tabicl_prior import TabICLPrior

    prior_cfg = cfg.prior_cfg
    if cfg.prior == "learnable":
        from tabzz.priors.learnable_hp_prior import LearnableHPPrior

        return LearnableHPPrior(
            cfg=cfg.learnable_hp_cfg,
            prior_cfg=prior_cfg,
            device=device,
        )
    if cfg.prior == "cells":
        from tabzz.priors.cells import make_cell_priors
        from tabzz.priors.family_mixture import FamilyMixturePrior

        return FamilyMixturePrior(make_cell_priors(prior_cfg, device))
    return TabICLPrior(prior_cfg, device=device)


def _components(cfg, device: str):
    """Build (model, prior, loss_fn, baseline) for an experiment config.

    Args:
        cfg: ExperimentConfig.
        device: Torch device string.

    Returns:
        (TabICLModel, Prior, Loss, Baseline).
    """
    from tabzz.adapters.tabicl_model import TabICLModel
    from tabzz.losses.registry import make_loss
    from tabzz.priors.baselines import make_baseline

    model = TabICLModel(cfg.model_cfg, device=device)
    prior = _make_prior(cfg, device)
    loss_fn = make_loss(cfg.loss, num_quantiles=cfg.model_cfg.num_quantiles)
    return model, prior, loss_fn, make_baseline(cfg.reward, loss_fn)


def _make_validator(cfg, loss_fn, device: str):
    """Fixed validation batches from the OpenML suite's held-out tasks (never trained on).

    The draw uses a constant seed, so every run and sweep setting is scored on the
    same batches. The test set (BeyondArena held-out) is never touched here.

    Args:
        cfg: ExperimentConfig.
        loss_fn: Scoring rule.
        device: Torch device string.

    Returns:
        A Validator.
    """
    from tabzz.eval.tabarena import build_partition, default_source
    from tabzz.priors.real_data_prior import RealDataPrior
    from tabzz.training.runner import Validator

    tc = cfg.training_cfg
    source = default_source()
    specs = source.list_regression_tasks()
    val_ids = build_partition([s.task_id for s in specs], held_out_frac=0.4, seed=0)["held_out"]
    val_prior = RealDataPrior(
        source,
        val_ids,
        total_rows=tc.val_seq_len or cfg.prior_cfg.max_seq_len,
        # Fixed at 4 datasets per batch so every preset scores the same val batches.
        train_frac=0.7,
        device=device,
        batch_size=_VAL_BATCH,
        n_workers=_data_workers(device),
        fast_draw=cfg.prior_cfg.fast_draw,
    )
    g = torch.Generator().manual_seed(12345)
    batches = [val_prior.sample(val_prior.batch_size, generator=g) for _ in range(tc.val_batches)]
    print(
        f"  validation: {len(batches)} fixed batches from {len(val_ids)} OpenML held-out "
        f"tasks, {val_prior.total_rows} rows each",
        flush=True,
    )
    return Validator(loss_fn, batches)


class _StopFlag:
    """SIGTERM handler (spot preemption notice): checkpoint at the next boundary and exit.

    A run stuck inside a long call never reaches a boundary (the regret arm once spent
    minutes per reference fit), so a timer force-exits after ``grace_s``. A second
    signal exits at once. Either way the exit code is 143, which the sweep driver
    treats as "preempted, rerun to resume" from the last checkpoint.

    Args:
        grace_s: Seconds to wait for a boundary before force-exiting.
    """

    def __init__(self, grace_s: float = 90.0) -> None:
        self.set = False
        self.grace_s = grace_s
        self._timer: threading.Timer | None = None

    def __call__(self, signum, frame) -> None:
        if self.set:
            print(f"  signal {signum} again: exiting now", flush=True)
            os._exit(143)
            return
        print(
            f"  signal {signum}: checkpointing at the next refresh boundary, then exiting "
            f"(force exit in {self.grace_s:.0f}s)",
            flush=True,
        )
        self.set = True
        self._timer = threading.Timer(self.grace_s, os._exit, args=(143,))
        self._timer.daemon = True
        self._timer.start()

    def cancel(self) -> None:
        """Stop the force-exit timer (the run reached a boundary and is exiting cleanly)."""
        if self._timer is not None:
            self._timer.cancel()


def _run(
    cfg,
    model,
    prior,
    loss_fn,
    baseline,
    seed: int,
    *,
    state_path: str | None = None,
    ckpt_every: int = 0,
    stop: _StopFlag | None = None,
):
    """Run the unified TrainingScheme for training_cfg.max_steps steps.

    With ``state_path``, resumes from it when it exists and writes a resumable
    checkpoint there every ``ckpt_every`` steps (at the next refresh boundary),
    and whenever ``stop`` is set.

    Args:
        cfg: ExperimentConfig.
        model: TabICLModel.
        prior: Base prior.
        loss_fn: Loss function.
        baseline: Reference floor.
        seed: Seed for the data-stream generator.
        state_path: Mid-run checkpoint file (None disables resume and checkpoints).
        ckpt_every: Steps between mid-run checkpoints (0 = only on ``stop``).
        stop: Flag that, once set, checkpoints and ends the run early.

    Returns:
        (optimizer, last loss, finished), finished is False when stopped early.
    """
    from tabzz.training.runner import EarlyStopper, run_loop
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
    tc = cfg.training_cfg
    validator = _make_validator(cfg, loss_fn, device=str(prior.device)) if tc.val_every else None

    # Share of steps whose weights the tilt actually moved: batches where the model beats
    # the reference on every dataset get zero clamped regret and hence uniform weights.
    tilt_stats = {"steps": 0, "tilted": 0, "ess_sum": 0.0}

    def log_metrics(step: int, metrics: dict) -> None:
        tilt_stats["steps"] += 1
        tilt_stats["tilted"] += metrics["ess_frac"] < 0.999
        tilt_stats["ess_sum"] += metrics["ess_frac"]
        if step % tc.eval_every == 0 or step == tc.max_steps or metrics.get("refreshed"):
            extra = "".join(
                f"  {k}={v:.4f}"
                for k, v in metrics.items()
                if k.startswith(
                    (
                        "kl_phi",
                        "pi_",
                        "family_beta",
                        "ref_",
                        "g_w",
                        "log_z",
                        "cap_frac",
                        "khat",
                        "w_max",
                        "gbar_",
                        "grad_norm",
                    )
                )
            )
            print(
                f"  step={step:5d}  loss={metrics['loss']:.4f}  excess={metrics['mean_excess']:.4f}"
                f"  beta={metrics['beta']:.3f}{'(SAT)' if metrics['beta_saturated'] else ''}"
                f"  ess={metrics['ess_frac']:.3f}  valid={metrics['valid_frac']:.2f}"
                f"  anchor={metrics['anchor']:.4g}  lr={metrics['lr']:.3g}{extra}",
                flush=True,
            )

    out = run_loop(
        scheme,
        g,
        tc.max_steps,
        validator=validator,
        val_every=tc.val_every,
        stopper=EarlyStopper(tc.patience),
        state_path=state_path,
        ckpt_every=ckpt_every,
        stop=stop,
        log_every=tc.log_every,
        on_metrics=log_metrics,
    )
    if tilt_stats["steps"]:
        n = tilt_stats["steps"]
        print(
            f"tilt summary: {tilt_stats['tilted']}/{n} steps tilted "
            f"({tilt_stats['tilted'] / n:.1%}), mean ess={tilt_stats['ess_sum'] / n:.3f}",
            flush=True,
        )
    return scheme.optimizer, out.last_loss, out.finished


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
        help="Override training_cfg.max_steps, cap the run to a feasible step budget.",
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
    parser.add_argument(
        "--ckpt-every",
        type=int,
        default=0,
        help="Write a resumable mid-run checkpoint every N steps (at the next refresh "
        "boundary). Needs --out; the state file is <out>.state and is deleted once "
        "--out is written. A rerun with the same --out resumes from it.",
    )
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # logs are tailed while runs go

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

    model, prior, loss_fn, baseline = _components(cfg, device)

    import signal
    from pathlib import Path

    state_path = f"{args.out}.state" if args.out is not None else None
    stop = _StopFlag()
    signal.signal(signal.SIGTERM, stop)
    optimizer, last_loss, finished = _run(
        cfg,
        model,
        prior,
        loss_fn,
        baseline,
        seed,
        state_path=state_path,
        ckpt_every=args.ckpt_every,
        stop=stop,
    )
    if not finished:
        sys.exit(143)  # 128 + SIGTERM: the sweep driver reruns this and resumes

    if args.out is not None:
        from tabzz.utils.checkpoint import save_checkpoint

        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        save_checkpoint(model.module, optimizer, epoch=0, loss=float(last_loss), path=args.out)
        Path(state_path).unlink(missing_ok=True)
        print(f"Saved checkpoint to {args.out}")

    print("Done.")


if __name__ == "__main__":
    main()
