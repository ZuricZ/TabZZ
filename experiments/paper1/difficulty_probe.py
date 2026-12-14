"""Probe: is synthetic difficulty predictable from HPs, or tied to the SCM instance? (not a test)

Decides how to shape the prior (docs/design/2026-09-28-tilt-normalizer-decision.md follow-up):

1. **Instance correlation (ICC).** Build N SCM instances (HPs, weights, trees, lazy scalers and
   column choice fixed) and draw R datasets from each with fresh causes and noise. The one-way
   ICC(1) of the regret gap = ℓ_θ − ℓ_orc says how much of the difficulty belongs to the
   instance. High ICC -> instance replay (PLR/ACCEL) can re-use hard instances.
2. **HP predictability.** 5-fold cross-validated R² of the instance-mean gap from the sampled
   HPs (gradient boosting and linear). High R² -> shape the HP distribution (weighted MLE of
   the tilt onto HPs). R² of a single draw from HPs is bounded by the ICC.

Gap is unclamped (clamp at 0 censors the easy half); the clamped g is reported too.

Usage:
    python -m experiments.paper1.difficulty_probe --instances 160 --reps 3 --device cuda
"""

import argparse
import random
import time

import numpy as np
import torch

_NUM_HPS = ("mlp_dropout_prob", "num_causes", "num_layers", "hidden_dim", "init_std", "noise_std")
_BOOL_HPS = (
    "block_wise_dropout",
    "is_causal",
    "y_is_effect",
    "in_clique",
    "sort_features",
    "pre_sample_cause_stats",
    "pre_sample_noise_std",
)


def _draw(scm, row_seed: int, col_seed: int, n_oracle: int):
    """One dataset from a fixed SCM instance: fresh causes and noise, fixed columns.

    The first call fits the instance's lazy state (scalers, trees) on its 2-D pass; later calls
    reuse it. Column choice is re-seeded with ``col_seed`` so every draw reads the same columns.

    Args:
        scm: An MLPSCM or TreeSCM (trees already wrapped fit-once).
        row_seed: Seed for causes and noise.
        col_seed: Seed for the column choice (same for all draws of the instance).
        n_oracle: Oracle re-draws.

    Returns:
        (X_raw, y_raw, y_oracle_raw) as ``sample_with_oracle`` returns them.
    """
    from tabzz.adapters.oracle_samples import ORACLE_CHUNK, _choose_columns, _redraw_target
    from tabzz.utils.seed import seed_all

    seed_all(row_seed)
    causes = scm.xsampler.sample()
    outputs = [causes]
    for layer in scm.layers:
        outputs.append(layer(outputs[-1]))
    h0 = outputs[1]
    torch_state, py_state = torch.get_rng_state(), random.getstate()
    torch.manual_seed(col_seed)
    random.seed(col_seed)
    X, y, col_y = _choose_columns(scm, causes, outputs[2:])
    torch.set_rng_state(torch_state)
    random.setstate(py_state)
    y_orc = torch.cat(
        [
            _redraw_target(scm, h0, col_y, min(ORACLE_CHUNK, n_oracle - k))
            for k in range(0, n_oracle, ORACLE_CHUNK)
        ],
        dim=-1,
    )
    y_orc = torch.where(torch.isfinite(y_orc), y_orc, float("nan"))
    if torch.isnan(X).any() or torch.isnan(y).any():
        return None
    return X, y, y_orc


def _features(hp: dict, ptype: str, nf: int) -> list[float]:
    """Numeric HP feature vector for one instance."""
    f = [float(hp[k]) for k in _NUM_HPS]
    f[4], f[5] = np.log(f[4]), np.log(f[5])
    f += [float(bool(hp[k])) for k in _BOOL_HPS]
    f += [float(ptype == "tree_scm"), float(nf), float(hp["sampling"] == "normal")]
    return f


def _icc1(G: np.ndarray) -> float:
    """One-way random-effects ICC(1) for an (N, R) table."""
    n, r = G.shape
    grand = G.mean()
    msb = r * ((G.mean(1) - grand) ** 2).sum() / (n - 1)
    msw = ((G - G.mean(1, keepdims=True)) ** 2).sum() / (n * (r - 1))
    return float((msb - msw) / (msb + (r - 1) * msw))


def main() -> None:
    """Generate instances, score the released model, print ICC and HP R²."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--instances", type=int, default=160)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--oracle", type=int, default=32)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    import joblib
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import cross_val_score

    from experiments.paper1.configs import CONFIGS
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
    T = args.seq_len
    train_size = T // 2
    loss_fn = make_loss("crps", num_quantiles=cfg.model_cfg.num_quantiles)
    ref = make_baseline("oracle_mc", loss_fn)

    rng = np.random.default_rng(args.seed)
    seed_all(args.seed)
    hps = sample_upstream_hp_dicts(args.instances * 2, pc.batch_size_per_gp)
    t0 = time.perf_counter()
    feats, rows, meta = [], [], []  # rows: (instance k, rep r, X, y, d, y_orc)
    k = n_cpu = 0
    for hp in hps:
        if k == args.instances:
            break
        base = int(rng.integers(0, 2**31 - 1))
        seed_all(base)
        nf = int(np.random.randint(pc.min_features, pc.max_features + 1))
        ptype = _sample_prior_type(True, False, (0.7, 0.3))

        # Bind the loop variables explicitly; gen() is only called within this iteration.
        def gen(dev: str, hp=hp, base=base, nf=nf, ptype=ptype) -> list:
            params = _reg2cls_params(T, nf, pc.max_features, 0, train_size, dev, hp)
            draws = []
            with torch.no_grad(), joblib.parallel_config(backend="threading"):
                seed_all(base)
                scm = _force_serial_tree_fits(_build_scm(ptype, hp, T, nf, dev))
                wrap_trees_fit_once(scm)
                for r in range(args.reps):
                    raw = _draw(scm, base + 1 + r, base, args.oracle)
                    if raw is None:
                        break
                    X_raw, y_raw, y_orc_raw = raw
                    seed_all(base + 7)  # Reg2Cls randomness (feature perm, categoricals) fixed
                    out = _postprocess(X_raw, y_raw, params, nf, train_size, dev, "regression")
                    if out is None or is_degenerate(
                        *out[:2], train_size, pc.min_target_std, "regression"
                    ):
                        break
                    y_orc = oracle_to_target_space(y_orc_raw, y_raw, train_size).float()
                    if not torch.isfinite(y_orc).all():
                        break
                    draws.append(tuple(t.cpu() for t in (*out, y_orc)))
            return draws

        try:
            draws = gen(args.device)
        except (torch.OutOfMemoryError, torch.AcceleratorError):
            torch.cuda.empty_cache()
            n_cpu += 1
            draws = gen("cpu")
        if len(draws) < args.reps:
            continue
        for r, dr in enumerate(draws):
            rows.append((k, r, *dr))
        feats.append(_features(hp, ptype, nf))
        meta.append(ptype if ptype == "tree_scm" else f"mlp causal={bool(hp['is_causal'])}")
        k += 1
        if k % 50 == 0:
            print(f"  {k} instances, {time.perf_counter() - t0:.0f}s", flush=True)
    gen_s = time.perf_counter() - t0
    print(
        f"generated {k} instances x {args.reps} reps in {gen_s:.0f}s ({n_cpu} on cpu)", flush=True
    )

    torch.cuda.empty_cache()
    model = TabICLModel(cfg.model_cfg, device=args.device)
    model.eval()
    gap = np.full((k, args.reps), np.nan)
    for s in range(0, len(rows), args.batch):
        chunk = rows[s : s + args.batch]
        B = len(chunk)
        batch = SyntheticBatch(
            X=torch.stack([c[2] for c in chunk]).float().to(args.device),
            y=torch.stack([c[3] for c in chunk]).float().to(args.device),
            d=torch.stack([c[4] for c in chunk]).long().to(args.device),
            seq_lens=torch.full((B,), T, dtype=torch.long, device=args.device),
            train_sizes=torch.full((B,), train_size, dtype=torch.long, device=args.device),
            task="regression",
            y_oracle=torch.stack([c[5] for c in chunk]).float().to(args.device),
        )
        with torch.no_grad():
            ell = loss_fn(model.forward_train(batch), batch).float()
        orc = ref(batch).to(ell.device)
        for i, c in enumerate(chunk):
            if bool(ref.last_valid[i]):
                gap[c[0], c[1]] = float(ell[i] - orc[i])
    ok = ~np.isnan(gap).any(1)
    G, F, M = gap[ok], np.array(feats)[ok], np.array(meta)[ok]
    print(f"valid instances {ok.sum()}/{k}; total {time.perf_counter() - t0:.0f}s", flush=True)

    within_sd = G.std(1, ddof=1).mean()
    print(
        f"gap mean {G.mean():.4f}  between-instance sd {G.mean(1).std(ddof=1):.4f}  "
        f"within-instance sd {within_sd:.4f}  clamped g mean {np.clip(G, 0, None).mean():.4f}"
    )
    print(f"ICC(1) gap          {_icc1(G):.3f}")
    print(f"ICC(1) clamped g    {_icc1(np.clip(G, 0, None)):.3f}")
    print(f"ICC(1) rank(gap)    {_icc1(np.argsort(np.argsort(G.ravel())).reshape(G.shape)):.3f}")
    for name in sorted(set(M)):
        sel = M == name
        if sel.sum() >= 5:
            print(
                f"    {name:<20} n={sel.sum():<4} gap={G[sel].mean():.4f}  ICC={_icc1(G[sel]):.3f}"
            )

    ybar, y0 = G.mean(1), G[:, 0]
    gbr = GradientBoostingRegressor(
        n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0
    )
    lin = RidgeCV(alphas=np.logspace(-3, 3, 13))
    for tgt_name, tgt in (("instance-mean gap", ybar), ("single-draw gap", y0)):
        r_g = cross_val_score(gbr, F, tgt, cv=5, scoring="r2").mean()
        r_l = cross_val_score(lin, F, tgt, cv=5, scoring="r2").mean()
        print(f"R² HPs -> {tgt_name:<18} boosting {r_g:.3f}  ridge {r_l:.3f}")
    gbr.fit(F, ybar)
    names = [*_NUM_HPS, *_BOOL_HPS, "tree", "num_features", "sampling_normal"]
    top = sorted(zip(gbr.feature_importances_, names, strict=True), reverse=True)[:6]
    print("top HPs (boosting importance): " + ", ".join(f"{n} {v:.2f}" for v, n in top))


if __name__ == "__main__":
    main()
