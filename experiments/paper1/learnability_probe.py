"""Probe: are hard synthetic instances learnable? (not a test)

That is, does their regret shrink as the context grows?

Follow-up to ``difficulty_probe`` (difficulty is an instance property, ICC 0.96). Replaying hard
instances only helps if they are hard-but-learnable. For each SCM instance one dataset of
``max_ctx + test`` rows is drawn; the same test rows are scored by the released model with the
first n context rows, n in ``--ctx``. The oracle CRPS on the test rows does not depend on n, so
gap(n) = ℓ_θ(n) − ℓ_orc is the model's excess at context n. Instances are binned by gap at the
training context (512): if the hardest quartile's gap shrinks strongly with n it is learnable
(context helps), if it stays flat it is hard at any n.

Usage:
    python -m experiments.paper1.learnability_probe --instances 150 --device cuda
"""

import argparse
import time

import numpy as np
import torch


def main() -> None:
    """Generate instances, score each context length, print gap by difficulty quartile."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--instances", type=int, default=150)
    p.add_argument("--ctx", default="128,512,2048")
    p.add_argument("--test", type=int, default=256)
    p.add_argument("--oracle", type=int, default=32)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()

    import joblib

    from experiments.paper1.configs import CONFIGS
    from experiments.paper1.difficulty_probe import _draw
    from tabzz.adapters.oracle_samples import oracle_to_target_space, wrap_trees_fit_once
    from tabzz.adapters.scm_factory import (
        _build_scm,
        _force_serial_tree_fits,
        _postprocess,
        _reg2cls_params,
        _sample_prior_type,
    )
    from tabzz.adapters.tabicl_model import TabICLModel
    from tabzz.adapters.upstream_hp import sample_upstream_hp_dicts
    from tabzz.interfaces.dataset import SyntheticBatch
    from tabzz.losses.registry import make_loss
    from tabzz.priors.baselines import make_baseline
    from tabzz.priors.degenerate import is_degenerate
    from tabzz.utils.seed import seed_all

    cfg = CONFIGS["s_synth_oracle_tilt_full"]
    pc = cfg.prior_cfg
    ctxs = [int(c) for c in args.ctx.split(",")]
    n_max, m = max(ctxs), args.test
    T = n_max + m
    rng = np.random.default_rng(args.seed)
    seed_all(args.seed)
    hps = sample_upstream_hp_dicts(args.instances * 2, pc.batch_size_per_gp)

    t0 = time.perf_counter()
    data, groups = [], []
    for hp in hps:
        if len(data) == args.instances:
            break
        base = int(rng.integers(0, 2**31 - 1))
        seed_all(base)
        nf = int(np.random.randint(pc.min_features, pc.max_features + 1))
        ptype = _sample_prior_type(True, False, (0.7, 0.3))

        # Bind the loop variables explicitly; gen() is only called within this iteration.
        def gen(dev: str, hp=hp, base=base, nf=nf, ptype=ptype):
            params = _reg2cls_params(T, nf, pc.max_features, 0, n_max, dev, hp)
            with torch.no_grad(), joblib.parallel_config(backend="threading"):
                seed_all(base)
                scm = _force_serial_tree_fits(_build_scm(ptype, hp, T, nf, dev))
                wrap_trees_fit_once(scm)
                raw = _draw(scm, base + 1, base, args.oracle)
                if raw is None:
                    return None
                X_raw, y_raw, y_orc_raw = raw
                out = _postprocess(X_raw, y_raw, params, nf, n_max, dev, "regression")
                if out is None or is_degenerate(*out[:2], n_max, pc.min_target_std, "regression"):
                    return None
                y_orc = oracle_to_target_space(y_orc_raw, y_raw, n_max).float()
                if not torch.isfinite(y_orc).all():
                    return None
                return tuple(t.cpu() for t in (*out, y_orc))

        try:
            d = gen(args.device)
        except (torch.OutOfMemoryError, torch.AcceleratorError):
            torch.cuda.empty_cache()
            d = gen("cpu")
        if d is None:
            continue
        data.append(d)
        groups.append(ptype if ptype == "tree_scm" else f"mlp causal={bool(hp['is_causal'])}")
        if len(data) % 25 == 0:
            print(f"  {len(data)} instances, {time.perf_counter() - t0:.0f}s", flush=True)
    k = len(data)
    print(f"generated {k} instances of {T} rows in {time.perf_counter() - t0:.0f}s", flush=True)

    torch.cuda.empty_cache()
    model = TabICLModel(cfg.model_cfg, device=args.device)
    model.eval()
    loss_fn = make_loss("crps", num_quantiles=cfg.model_cfg.num_quantiles)
    ref = make_baseline("oracle_mc", loss_fn)
    gap = np.full((k, len(ctxs)), np.nan)
    for j, n in enumerate(ctxs):
        rows = torch.cat([torch.arange(n), torch.arange(n_max, T)])
        bs = max(1, 8192 // (n + m))
        for s in range(0, k, bs):
            ch = data[s : s + bs]
            B = len(ch)
            batch = SyntheticBatch(
                X=torch.stack([c[0][rows] for c in ch]).float().to(args.device),
                y=torch.stack([c[1][rows] for c in ch]).float().to(args.device),
                d=torch.stack([c[2] for c in ch]).long().to(args.device),
                seq_lens=torch.full((B,), n + m, dtype=torch.long, device=args.device),
                train_sizes=torch.full((B,), n, dtype=torch.long, device=args.device),
                task="regression",
                y_oracle=torch.stack([c[3][rows] for c in ch]).float().to(args.device),
            )
            with torch.no_grad():
                ell = loss_fn(model.forward_train(batch), batch).float()
            orc = ref(batch).to(ell.device)
            for i in range(B):
                if bool(ref.last_valid[i]):
                    gap[s + i, j] = float(ell[i] - orc[i])
        print(f"  scored ctx={n}", flush=True)

    ok = ~np.isnan(gap).any(1)
    G, grp = gap[ok], np.array(groups)[ok]
    j512 = ctxs.index(512) if 512 in ctxs else 0
    head = "  ".join(f"n={n:<5}" for n in ctxs)
    print(f"\nvalid {ok.sum()}/{k}.  mean gap by context:")
    print(f"  {'':<22}{head}   shrink n={ctxs[0]}->{ctxs[-1]}")

    def row(name: str, sel: np.ndarray) -> None:
        g = G[sel].mean(0)
        shrink = 1 - g[-1] / g[0] if g[0] > 0 else float("nan")
        cells = "  ".join(f"{v:.4f} " for v in g)
        print(f"  {name:<22}{cells}  {shrink:>6.0%}   (n_inst={int(sel.sum())})")

    row("all", np.ones(len(G), bool))
    q = np.quantile(G[:, j512], [0.25, 0.5, 0.75])
    bins = np.digitize(G[:, j512], q)
    for b, name in enumerate(("Q1 easiest @512", "Q2", "Q3", "Q4 hardest @512")):
        row(name, bins == b)
    for name in sorted(set(grp)):
        row(name, grp == name)
    top = G[:, j512] >= q[2]
    frac_flat = float((G[top, -1] > 0.8 * G[top, j512]).mean())
    print(
        f"\nhardest quartile: {frac_flat:.0%} keep >80% of their 512-gap "
        f"at n={ctxs[-1]} (hard at any n)"
    )
    rank_gap = np.argsort(np.argsort(G[:, j512]))
    rank_drop = np.argsort(np.argsort(G[:, j512] - G[:, -1]))
    rho = np.corrcoef(rank_gap, rank_drop)[0, 1]
    print(f"spearman(gap@512, absolute drop 512->{ctxs[-1]}): {rho:.2f}")


if __name__ == "__main__":
    main()
