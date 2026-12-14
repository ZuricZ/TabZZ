"""Run the TabArena regression benchmark on a TabZZ checkpoint.

Examples:
    # Released checkpoint, in-context, dev pool, a few splits per task:
    conda run -n tabzz python -m experiments.tabarena.run \
        --pool dev --mode in_context --splits-per-task 3 --device cuda

    # Real-data finetuning on the dev pool:
    conda run -n tabzz python -m experiments.tabarena.run \
        --pool dev --mode finetune --splits-per-task 3 --device cuda

    # Final numbers on the held-out pool (must opt in):
    conda run -n tabzz python -m experiments.tabarena.run \
        --pool held_out --mode in_context --allow-held-out --device cuda

Needs the optional [bench] extra (tabarena; openml is the fallback).
"""

import argparse
from pathlib import Path

from tabzz.config.base import ModelConfig
from tabzz.eval.tabarena import (
    FinetunePredictor,
    InContextPredictor,
    TaskSpec,
    build_partition,
    default_source,
    format_summary,
    run_tabarena,
    to_csv,
)
from tabzz.losses.crps import CRPSLoss
from tabzz.priors.baselines import RegretBaseline


def select_eval_specs(
    all_specs: list[TaskSpec], pool: str, *, exclude: dict[str, str] | None = None
) -> list[TaskSpec]:
    """Tasks of one pool, labeled with it.

    "dev" / "held_out" come from the fixed partition (built on *all* tasks, so exclusions
    never shift it); "all" is every task minus ``exclude``.

    Args:
        all_specs: Every task of the benchmark.
        pool: "dev", "held_out" or "all".
        exclude: {task name: reason} dropped from the "all" pool.

    Returns:
        TaskSpecs with ``pool`` set.
    """
    if pool == "all":
        keep = [s for s in all_specs if s.name not in (exclude or {})]
    else:
        part = build_partition([s.task_id for s in all_specs], held_out_frac=0.4, seed=0)
        ids = set(part[pool])
        keep = [s for s in all_specs if s.task_id in ids]
    return [
        TaskSpec(
            task_id=s.task_id, name=s.name, n_rows=s.n_rows, n_features=s.n_features, pool=pool
        )
        for s in keep
    ]


def main() -> None:
    """Parse CLI args, run the benchmark, print and save the summary."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--pool",
        choices=["dev", "held_out", "all"],
        default="dev",
        help="Task pool. 'all' = every task of the benchmark minus EVAL_EXCLUDE (needs "
        "--allow-held-out); use it when nothing trains on the benchmark, for more tasks.",
    )
    p.add_argument(
        "--train-corpus",
        default=None,
        help="train_corpus.csv of a corpus-trained checkpoint: its kept tasks join the "
        "overlap guard's dev pool, so the eval set is checked against them too.",
    )
    p.add_argument("--mode", choices=["in_context", "finetune"], default="in_context")
    p.add_argument("--splits-per-task", type=int, default=None)
    p.add_argument("--num-quantiles", type=int, default=999)
    p.add_argument(
        "--reward",
        choices=["crps", "rmse", "tabpfn"],
        default="rmse",
        help="Regret reference: 'rmse' (cheap MSE GBDT, TabArena-native), "
        "'crps' (MultiQuantile GBDT, strictly proper), or 'tabpfn' (TabPFN "
        "foundation-model competitor, proper CRPS, GPU forward pass).",
    )
    p.add_argument("--device", default="cpu")
    p.add_argument("--checkpoint", default=None, help="Path to a local TabICL checkpoint.")
    p.add_argument(
        "--loaded-checkpoint",
        default=None,
        help="Path to a post-trained checkpoint (save_checkpoint format). Scored via "
        "LoadedCheckpointPredictor with the paper1 full model_cfg (lora_rank=16).",
    )
    p.add_argument(
        "--loaded-config",
        default=None,
        help="paper1 config name whose model_cfg built the --loaded-checkpoint. "
        "Guarantees the eval arch matches training (lora_rank, pretrained, head).",
    )
    p.add_argument("--n-estimators", type=int, default=2)
    p.add_argument("--allow-held-out", action="store_true")
    p.add_argument(
        "--allow-ensemble-mismatch",
        action="store_true",
        help="Skip the predictor/TabPFN-reference ensembling-parity check (audit F18).",
    )
    p.add_argument(
        "--benchmark",
        choices=["openml_suite", "beyondarena"],
        default="openml_suite",
        help="Data source: openml_suite (OpenML curated regression suite, official "
        "splits) or beyondarena (BeyondArena IID small-regression, HF data).",
    )
    p.add_argument(
        "--suite",
        type=int,
        default=335,
        help="OpenML regression suite id (335=num+cat, 336=num, 353=CTR23).",
    )
    p.add_argument(
        "--max-instances",
        type=int,
        default=10000,
        help="BeyondArena: keep only datasets with <= this many rows (unstarved FM).",
    )
    p.add_argument(
        "--split-types",
        default="random",
        help="BeyondArena: comma-separated subset of random,grouped,temporal.",
    )
    p.add_argument(
        "--max-context",
        type=int,
        default=8192,
        help="Cap in-context training rows the model conditions on "
        "(subsampled) to avoid OOM; GBDT reference uses full train.",
    )
    p.add_argument(
        "--max-tasks",
        type=int,
        default=None,
        help="Keep only the first N tasks in the pool (small panels / smoke runs).",
    )
    p.add_argument("--out", default=None, help="CSV output path.")
    p.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Run seed: passed to FinetunePredictor's per-step context/target "
        "partition (finetune mode) and recorded in every output row's 'seed' "
        "column (M8), so per-seed CSVs can be concatenated and averaged by "
        "paired_task_level.",
    )
    p.add_argument(
        "--skip-overlap-check",
        action="store_true",
        help="Bypass the dev-pool/eval-set overlap guard (audit F19). Only applies to "
        "--benchmark beyondarena, where the guard loads the OpenML dev pool (suite "
        "--suite) to check it against the BeyondArena tasks about to be evaluated. "
        "Skipping means eval numbers are NOT verified free of dev-tuning contamination.",
    )
    args = p.parse_args()

    if args.benchmark == "beyondarena":
        from tabzz.eval.tabarena import BeyondArenaSource

        source = BeyondArenaSource(
            max_instances=args.max_instances,
            task_types=tuple(args.split_types.split(",")),
        )
    else:
        source = default_source(suite_id=args.suite)
    exclude = {}
    if args.benchmark == "beyondarena":
        from tabzz.eval.tabarena.beyondarena import EVAL_EXCLUDE

        exclude = EVAL_EXCLUDE
    specs = select_eval_specs(source.list_regression_tasks(), args.pool, exclude=exclude)
    if args.max_tasks is not None:
        specs = specs[: args.max_tasks]

    if args.skip_overlap_check:
        print(
            "WARNING: --skip-overlap-check set; the dev-pool/eval-set overlap guard "
            "(audit F19) was NOT run. Eval numbers are not verified free of dev-tuning "
            "contamination."
        )
    elif args.benchmark == "beyondarena":
        # BeyondArena is the independent eval suite F19 is about; the OpenML suite is
        # the dev pool method development is tuned on. Checking requires loading that
        # dev pool here, which this benchmark choice would not otherwise touch (needs
        # the optional `openml` dependency and its own network/cache access).
        from tabzz.eval.tabarena.overlap import assert_disjoint, group_warnings, load_dev_pool

        print(
            f"Checking dev-pool (OpenML suite {args.suite}) / eval-set (BeyondArena) "
            "overlap (F19)..."
        )
        extra = None
        if args.train_corpus:
            import pandas as pd

            corpus = pd.read_csv(args.train_corpus)
            extra = corpus.loc[corpus["keep"], "tid"].astype(int).tolist()
        dev_pool = load_dev_pool(suite_id=args.suite, extra_task_ids=extra)
        eval_pool = [(s.name, source.load_task(s.task_id)) for s in specs]
        try:
            overlap_warnings = assert_disjoint(dev_pool, eval_pool)
        except ValueError as e:
            raise SystemExit(
                f"{e}\nRefusing to evaluate: eval-set dataset(s) also appear in the OpenML "
                "dev pool (audit F19). Pass --skip-overlap-check to bypass (not recommended "
                "for numbers that will be reported)."
            ) from e
        for kind, ws in group_warnings(overlap_warnings).items():
            print(f"{len(ws)} {kind} warning(s):")
            for w in ws:
                print(f"  {w}")
        print(
            f"Overlap check OK: {len(dev_pool)} OpenML train+val datasets vs "
            f"{len(eval_pool)} eval datasets."
        )
    # --benchmark openml_suite has no separate eval suite loaded in this run (dev and
    # held_out are both drawn from the same OpenML catalog), so F19 does not apply here.

    loss_fn = CRPSLoss(num_quantiles=args.num_quantiles)
    if args.reward == "tabpfn":
        from tabzz.priors.baselines import TabPFNRegretBaseline

        reference = TabPFNRegretBaseline(
            loss_fn,
            num_quantiles=args.num_quantiles,
            device=args.device,
            n_estimators=args.n_estimators,
        )
    else:
        reference = RegretBaseline(loss_fn, num_quantiles=args.num_quantiles, metric=args.reward)

    if args.mode == "in_context":
        if args.loaded_checkpoint is not None:
            from tabzz.eval.tabarena import LoadedCheckpointPredictor

            if args.loaded_config is not None:
                from experiments.paper1.configs import CONFIGS

                model_cfg = CONFIGS[args.loaded_config].model_cfg
            else:
                # Fallback: the post-training arch (grouped pretrained + LoRA-16).
                model_cfg = ModelConfig(
                    task="regression",
                    num_quantiles=args.num_quantiles,
                    lora_rank=16,
                    pretrained=True,
                )
            predictor = LoadedCheckpointPredictor(
                model_cfg, args.loaded_checkpoint, device=args.device
            )
        else:
            from tabzz.adapters.tabicl_regressor import RealTabICLRegressor

            reg_kwargs = {"model_path": args.checkpoint} if args.checkpoint else {}
            regressor = RealTabICLRegressor(
                device=args.device,
                n_estimators=args.n_estimators,
                num_quantiles=args.num_quantiles,
                **reg_kwargs,
            )
            predictor = InContextPredictor(regressor, max_context=args.max_context)
    else:
        model_cfg = ModelConfig(task="regression", num_quantiles=args.num_quantiles)
        predictor = FinetunePredictor(model_cfg, device=args.device, seed=args.seed)

    pred_ens = (
        1 if args.loaded_checkpoint is not None or args.mode == "finetune" else args.n_estimators
    )
    ref_ens = args.n_estimators if args.reward == "tabpfn" else 1
    if args.reward == "tabpfn" and pred_ens != ref_ens and not args.allow_ensemble_mismatch:
        raise SystemExit(
            f"Ensembling mismatch: predictor n_estimators={pred_ens}, TabPFN reference={ref_ens}. "
            "Regret would include a constant ensembling gap (audit F18). Pass --n-estimators "
            f"{pred_ens} or --allow-ensemble-mismatch."
        )
    print(f"ensembling: predictor={pred_ens} reference={ref_ens}")

    result = run_tabarena(
        source,
        specs,
        predictor,
        reference,
        pool=args.pool,
        mode=args.mode,
        num_quantiles=args.num_quantiles,
        splits_per_task=args.splits_per_task,
        device=args.device,
        allow_held_out=args.allow_held_out,
        seed=args.seed,
    )

    print(format_summary(result))
    out = args.out or f"runs/tabarena/{args.pool}_{args.mode}.csv"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    to_csv(result, out)
    print(f"\nPer-split records written to {out}")
    if not result.records:
        # A gate that scored nothing must not look like a pass.
        raise SystemExit("No splits were scored (every task was skipped); see the log above.")


if __name__ == "__main__":
    main()
