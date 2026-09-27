"""Box probe for the synthetic oracle tilt: generation cost and regret size (not a test).

For each dataset length, draws a few batches from the synthetic prior with oracle draws,
scores the released model on the cross-fit score half, and prints: seconds per batch, mean
model CRPS, mean oracle CRPS, mean clamped regret g, share of datasets with g > 0, and the
Monte Carlo noise of the oracle CRPS (from two half-ensembles). The tilt only makes sense if
mean g is well above that noise (design 2026-09-27, §7).

Usage:
    python -m experiments.paper1.oracle_probe --lens 512,1024 --oracle 64 --batches 4 --device cuda
"""

import argparse
import dataclasses
import time

import torch


def main() -> None:
    """Parse arguments and print one summary line per dataset length."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--lens", default="512,1024")
    p.add_argument("--oracle", type=int, default=64)
    p.add_argument("--batches", type=int, default=4)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    from experiments.paper1.configs import CONFIGS
    from tabzz.adapters.tabicl_model import TabICLModel
    from tabzz.adapters.tabicl_prior import TabICLPrior
    from tabzz.losses.crps import crps_ensemble
    from tabzz.losses.registry import make_loss
    from tabzz.priors.baselines import make_baseline
    from tabzz.utils.batch_rows import split_query_rows

    cfg = CONFIGS["s_synth_oracle_tilt_full"]
    model = TabICLModel(cfg.model_cfg, device=args.device)
    model.eval()
    loss_fn = make_loss("crps", num_quantiles=cfg.model_cfg.num_quantiles)
    ref = make_baseline("oracle_mc", loss_fn)
    for seq_len in (int(s) for s in args.lens.split(",")):
        pc = dataclasses.replace(cfg.prior_cfg, max_seq_len=seq_len, oracle_samples=args.oracle)
        prior = TabICLPrior(pc, device=args.device)
        g = torch.Generator().manual_seed(0)
        stats = {k: [] for k in ("sec", "ell", "orc", "g", "pos", "mc", "valid")}
        for _ in range(args.batches):
            t0 = time.perf_counter()
            batch = prior.sample(pc.batch_size, generator=g)
            stats["sec"].append(time.perf_counter() - t0)
            score, _ = split_query_rows(batch, g)
            with torch.no_grad():
                ell = loss_fn(model.forward_train(score), score).float()
            orc = ref(score).to(ell.device)
            v = ref.last_valid.to(ell.device)
            n = int(score.train_sizes.min())
            ens, y = score.y_oracle[:, n:].nan_to_num(), score.y[:, n:]
            h = ens.shape[-1] // 2
            half_gap = (crps_ensemble(ens[..., :h], y) - crps_ensemble(ens[..., h:], y)).mean(-1)
            gap = ell - orc
            stats["ell"].append(float(ell[v].mean()))
            stats["orc"].append(float(orc[v].mean()))
            stats["g"].append(float(gap.clamp(min=0)[v].mean()))
            stats["pos"].append(float((gap > 0)[v].float().mean()))
            stats["mc"].append(float(half_gap.abs()[v].mean()) / 2)
            stats["valid"].append(float(v.float().mean()))
        mean = {k: sum(x) / len(x) for k, x in stats.items()}
        print(
            f"len={seq_len}  M={args.oracle}  gen={mean['sec']:.1f}s/batch  "
            f"model={mean['ell']:.4f}  oracle={mean['orc']:.4f}  g={mean['g']:.4f}  "
            f"g>0={mean['pos']:.0%}  mc_noise~{mean['mc']:.4f}  valid={mean['valid']:.0%}",
            flush=True,
        )


if __name__ == "__main__":
    main()
