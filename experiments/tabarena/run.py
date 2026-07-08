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
    default_source,
    format_summary,
    load_partition,
    run_tabarena,
    to_csv,
)
from tabzz.eval.tabarena.loader import TaskSpec
from tabzz.losses.crps import CRPSLoss
from tabzz.priors.baselines import RegretBaseline


def main() -> None:
    """Parse CLI args, run the benchmark, print and save the summary."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pool", choices=["dev", "held_out"], default="dev")
    p.add_argument("--mode", choices=["in_context", "finetune"], default="in_context")
    p.add_argument("--splits-per-task", type=int, default=None)
    p.add_argument("--num-quantiles", type=int, default=999)
    p.add_argument(
        "--reward",
        choices=["crps", "rmse"],
        default="rmse",
        help="Regret metric: 'rmse' (cheap MSE GBDT, TabArena-native) "
        "or 'crps' (MultiQuantile GBDT, strictly proper).",
    )
    p.add_argument("--device", default="cpu")
    p.add_argument("--checkpoint", default=None, help="Path to a local TabICL checkpoint.")
    p.add_argument("--n-estimators", type=int, default=2)
    p.add_argument("--allow-held-out", action="store_true")
    p.add_argument("--out", default=None, help="CSV output path.")
    args = p.parse_args()

    source = default_source()
    part = load_partition()
    specs = [
        TaskSpec(task_id=tid, name=str(tid), n_rows=0, n_features=0, pool=args.pool)
        for tid in part[args.pool]
    ]

    loss_fn = CRPSLoss(num_quantiles=args.num_quantiles)
    reference = RegretBaseline(loss_fn, num_quantiles=args.num_quantiles, metric=args.reward)

    if args.mode == "in_context":
        from tabzz.adapters.tabicl_regressor import RealTabICLRegressor

        reg_kwargs = {"model_path": args.checkpoint} if args.checkpoint else {}
        regressor = RealTabICLRegressor(
            device=args.device,
            n_estimators=args.n_estimators,
            num_quantiles=args.num_quantiles,
            **reg_kwargs,
        )
        predictor = InContextPredictor(regressor)
    else:
        model_cfg = ModelConfig(task="regression", num_quantiles=args.num_quantiles)
        predictor = FinetunePredictor(model_cfg, device=args.device)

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
    )

    print(format_summary(result))
    out = args.out or f"runs/tabarena/{args.pool}_{args.mode}.csv"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    to_csv(result, out)
    print(f"\nPer-split records written to {out}")


if __name__ == "__main__":
    main()
