"""Probe: what makes a synthetic dataset hard for the released model? (not a test)

Follow-up to ``difficulty_probe`` (difficulty is an SCM-instance property, and HPs explain
R² ≈ 0.1-0.2 of it).
For each instance one T=512 dataset is drawn and the regret gap = ℓ_θ − ℓ_orc is related to
properties computed from the realized data and its oracle ensemble:

- signal: ``orc_r2`` (share of var(y) explained by the oracle mean = ceiling R²), ``orc_crps``;
- shape of the function: ``lin_r2``, ``rf_r2``, ``nonlin`` = rf_r2 − lin_r2, ``knn_r2``;
- model-specific failure: ``rf_minus_icl`` = rf_r2 − (TabICL median R²); > 0 means a random
  forest beats TabICL on the same context (the region a tilt should target);
- target / noise shape: y skew, kurtosis, share of unique y, heteroscedasticity (CV of per-row
  oracle sd), oracle skew (non-Gaussian noise);
- inputs: active features, share of low-cardinality (categorical-like) columns.

Prints Spearman correlations with the gap, cross-validated R² of the gap from these properties
(to compare with HPs), and the medians of each property in the easiest vs hardest quartile.

Usage:
    python -m experiments.paper1.hardness_probe --instances 400 --device cuda
"""

import argparse
import time

import numpy as np
import torch


def _r2(pred: np.ndarray, y: np.ndarray) -> float:
    return float(1 - ((y - pred) ** 2).mean() / max(y.var(), 1e-12))


def _skew(v: np.ndarray, axis: int = 0) -> np.ndarray:
    c = v - v.mean(axis, keepdims=True)
    return (c**3).mean(axis) / np.maximum(c.std(axis) ** 3, 1e-12)


def _props(
    X: np.ndarray,
    y: np.ndarray,
    orc: np.ndarray,
    d: int,
    n: int,
    icl_med: np.ndarray,
    orc_crps: float,
) -> dict[str, float]:
    """Data-derived properties of one dataset (test rows are ``n:``)."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.neighbors import KNeighborsRegressor

    X = X[:, :d]
    Xtr, ytr, Xte, yte = X[:n], y[:n], X[n:], y[n:]
    lin = RidgeCV(alphas=np.logspace(-3, 3, 7)).fit(Xtr, ytr).predict(Xte)
    rf = RandomForestRegressor(200, min_samples_leaf=2, n_jobs=-1, random_state=0)
    rf = rf.fit(Xtr, ytr).predict(Xte)
    knn = KNeighborsRegressor(10).fit(Xtr, ytr).predict(Xte)
    lin_r2, rf_r2 = _r2(lin, yte), _r2(rf, yte)
    orc_sd = orc[n:].std(1)
    card = np.array([len(np.unique(X[:, j])) for j in range(d)])
    c = y - y.mean()
    return {
        "orc_r2": _r2(orc[n:].mean(1), yte),
        "orc_crps": orc_crps,
        "lin_r2": lin_r2,
        "rf_r2": rf_r2,
        "knn_r2": _r2(knn, yte),
        "nonlin": rf_r2 - lin_r2,
        "icl_r2": _r2(icl_med, yte),
        "rf_minus_icl": rf_r2 - _r2(icl_med, yte),
        "y_skew": float(abs(_skew(y))),
        "y_kurt": float((c**4).mean() / max(c.var() ** 2, 1e-12)),
        "y_unique": len(np.unique(np.round(y, 6))) / len(y),
        "hetero": float(orc_sd.std() / max(orc_sd.mean(), 1e-12)),
        "orc_skew": float(np.abs(_skew(orc[n:], axis=1)).mean()),
        "n_feat": float(d),
        "cat_share": float((card <= 10).mean()),
    }


def main() -> None:
    """Generate instances, score them, print which data properties track the gap."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--instances", type=int, default=400)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--oracle", type=int, default=32)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=2)
    args = p.parse_args()

    import joblib
    from scipy.stats import spearmanr
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.model_selection import cross_val_score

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
    from tabzz.losses.crps import crps_ensemble
    from tabzz.losses.registry import make_loss
    from tabzz.priors.degenerate import is_degenerate
    from tabzz.utils.seed import seed_all

    cfg = CONFIGS["s_synth_oracle_tilt_full"]
    pc = cfg.prior_cfg
    T = args.seq_len
    n = T // 2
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
            params = _reg2cls_params(T, nf, pc.max_features, 0, n, dev, hp)
            with torch.no_grad(), joblib.parallel_config(backend="threading"):
                seed_all(base)
                scm = _force_serial_tree_fits(_build_scm(ptype, hp, T, nf, dev))
                wrap_trees_fit_once(scm)
                raw = _draw(scm, base + 1, base, args.oracle)
                if raw is None:
                    return None
                X_raw, y_raw, y_orc_raw = raw
                out = _postprocess(X_raw, y_raw, params, nf, n, dev, "regression")
                if out is None or is_degenerate(*out[:2], n, pc.min_target_std, "regression"):
                    return None
                y_orc = oracle_to_target_space(y_orc_raw, y_raw, n).float()
                if not torch.isfinite(y_orc).all():
                    return None
                return tuple(t.cpu() for t in (*out, y_orc))

        try:
            dd = gen(args.device)
        except (torch.OutOfMemoryError, torch.AcceleratorError):
            torch.cuda.empty_cache()
            dd = gen("cpu")
        if dd is None:
            continue
        data.append(dd)
        groups.append(
            "tree"
            if ptype == "tree_scm"
            else ("mlp causal" if hp["is_causal"] else "mlp non-causal")
        )
    k = len(data)
    print(f"generated {k} instances in {time.perf_counter() - t0:.0f}s", flush=True)

    torch.cuda.empty_cache()
    model = TabICLModel(cfg.model_cfg, device=args.device)
    model.eval()
    loss_fn = make_loss("crps", num_quantiles=cfg.model_cfg.num_quantiles)
    rows = []
    for s in range(0, k, args.batch):
        ch = data[s : s + args.batch]
        B = len(ch)
        batch = SyntheticBatch(
            X=torch.stack([c[0] for c in ch]).float().to(args.device),
            y=torch.stack([c[1] for c in ch]).float().to(args.device),
            d=torch.stack([c[2] for c in ch]).long().to(args.device),
            seq_lens=torch.full((B,), T, dtype=torch.long, device=args.device),
            train_sizes=torch.full((B,), n, dtype=torch.long, device=args.device),
            task="regression",
        )
        with torch.no_grad():
            q = model.forward_train(batch)
            ell = loss_fn(q, batch).float().cpu().numpy()
        med = q[..., q.shape[-1] // 2].float().cpu().numpy()
        for i, c in enumerate(ch):
            X, y, d, orc = c[0].numpy(), c[1].numpy(), int(c[2]), c[3].numpy()
            orc_crps = float(crps_ensemble(c[3][n:], c[1][n:]).mean())
            pr = _props(X, y, orc, d, n, med[i], orc_crps)
            pr["gap"] = float(ell[i]) - orc_crps
            rows.append(pr)
    print(f"scored in {time.perf_counter() - t0:.0f}s total\n", flush=True)

    names = [k_ for k_ in rows[0] if k_ != "gap"]
    P = np.array([[r[k_] for k_ in names] for r in rows])
    g = np.array([r["gap"] for r in rows])
    grp = np.array(groups)
    q1, q3 = np.quantile(g, [0.25, 0.75])
    print(f"{'property':<14}{'spearman':>9}{'easiest Q1':>12}{'hardest Q4':>12}")
    order = sorted(range(len(names)), key=lambda j: -abs(spearmanr(P[:, j], g)[0]))
    for j in order:
        rho = spearmanr(P[:, j], g)[0]
        print(
            f"{names[j]:<14}{rho:>9.2f}{np.median(P[g <= q1, j]):>12.3f}"
            f"{np.median(P[g >= q3, j]):>12.3f}"
        )
    print("\ngroup share in hardest quartile vs overall:")
    for name in sorted(set(grp)):
        print(f"  {name:<16}{(grp[g >= q3] == name).mean():>6.0%}  vs {(grp == name).mean():>5.0%}")

    gbr = GradientBoostingRegressor(
        n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0
    )
    pre = [j for j, nm in enumerate(names) if nm not in ("icl_r2", "rf_minus_icl")]
    for label, cols in (
        ("all properties", list(range(len(names)))),
        ("without TabICL-derived", pre),
    ):
        r2 = cross_val_score(gbr, P[:, cols], g, cv=5, scoring="r2").mean()
        print(f"CV R² gap <- {label:<24}{r2:.3f}")
    gbr.fit(P[:, pre], g)
    top = sorted(zip(gbr.feature_importances_, [names[j] for j in pre], strict=True), reverse=True)[
        :6
    ]
    print(
        "top (boosting importance, no TabICL-derived): "
        + ", ".join(f"{nm} {v:.2f}" for v, nm in top)
    )


if __name__ == "__main__":
    main()
