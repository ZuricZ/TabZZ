"""Probe: is TabICL-v2's regression predictive a martingale under resampling? (not a test)

A coherent (Bayesian) predictive rule F_n(y | x; D_n) satisfies, for a fixed query x*,

    F_n(y | x*) = E[ F_{n+1}(y | x*; D_n ∪ {(x', y')}) ],   x' ~ context rows, y' ~ F_n(· | x'),

and, iterating, F_n = E[F_{n+j}] for every j (Fong, Holmes & Walker 2023; tested for LLM ICL by
Falck et al. ICML 2024; assumed by the TabPFN martingale posteriors of Nagler & Rügamer 2025 and
TabMGP, Ng et al. ICML 2026). This is the row-wise counterpart of the column-wise marginalization
marginalization check of Klötergens et al. (arXiv 2608.06004; not a martingale gap), whose
TV-on-20-equal-mass-bins metric is borrowed.

For each BeyondArena task, context size n and repeat, M predictive-resampling chains of k steps
are run: each step draws x' from the original context rows, draws y' from the rule's current
predictive at x', appends (x', y') and re-predicts the Q held-out queries. At step j the mixture
F̄_j = mean over chains of F_{n+j} is compared with F_n:

- ``tv``: TV between F_n and F̄_j on F_n's 20 equal-mass bins (Klötergens et al.);
- ``cramer``: ∫(F_n − F̄_j)² dy / sd_n (CRPS-consistent distance, scale-free);
- ``drift``: (mean F̄_j − mean F_n) / sd_n, signed and absolute; ``t``: the same drift over its
  Monte Carlo se across chains (t_{M−1} under the null), ``frac_t``: share of queries |t| > 2.64;
- ``spread``: log(sd F̄_j / sd_n) (0 under the null); ``epi``: mean chain sd / sd_n (should fall).

Does the gap matter for prediction?

- (a) ``dcrps``: CRPS(F̄_j) − CRPS(F_n) on the true query targets, both on the same grid, relative
  to CRPS(F_n), with the O(1/M) Monte Carlo inflation removed; ``dcrps_t`` its paired t.
  < 0 means averaging over the rule's own resampling (a coherentized predictive) is more
  accurate, i.e. the incoherence costs accuracy.
- (b) within-unit Spearman over queries of the per-query gap (TV) with the per-query error of F_n:
  ``rho_crps`` (CRPS / sd_n) and ``rho_pit`` (|PIT − 0.5|). Within a unit, so task difficulty
  and n cannot drive it.

Null control: the conjugate Bayesian linear model (Normal-Inverse-Gamma) is an exact martingale,
so running it through the same pipeline gives the statistics' Monte Carlo/discretization floor.

Work units (task, n, repeat) are split round-robin over ``--num-shards`` processes; each writes
``<out>/shard<i>.jsonl``. ``--report`` aggregates.

Usage:
    python -m experiments.paper1.martingale_probe --out runs/martingale --shard 0 --num-shards 4
    python -m experiments.paper1.martingale_probe --out runs/martingale --report
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

TAU = np.linspace(0.0, 1.0, 1001)[1:-1]
_EDGES = np.linspace(0.05, 0.95, 19)
_GRID = 400


class TabICLRule:
    """The released regressor (full sklearn pipeline, fixed ensemble seed) as a predictive rule."""

    name = "tabicl"

    def __init__(self, device: str, n_estimators: int, amp: str = "auto") -> None:
        from tabzz.adapters.tabicl_regressor import RealTabICLRegressor

        self._reg = RealTabICLRegressor(
            device=device,
            n_estimators=n_estimators,
            num_quantiles=len(TAU),
            num_ref_quantiles=len(TAU),
            reuse_model=True,
            use_amp={"auto": "auto", "on": True, "off": False}[amp],
        )

    def __call__(self, Xc: np.ndarray, yc: np.ndarray, Xq: np.ndarray) -> np.ndarray:
        X = np.vstack([Xc, Xq])
        y = np.concatenate([yc, np.zeros(len(Xq), dtype=yc.dtype)])
        return self._reg._quantiles_for(X, y, len(yc))


class BLRRule:
    """Conjugate Bayesian linear regression (NIG prior): an exact martingale, the null control."""

    name = "blr"

    def __init__(self, v0: float = 10.0, a0: float = 1.0, b0: float = 1.0) -> None:
        self.v0, self.a0, self.b0 = v0, a0, b0

    def __call__(self, Xc: np.ndarray, yc: np.ndarray, Xq: np.ndarray) -> np.ndarray:
        from scipy.stats import t as student_t

        A = np.hstack([np.ones((len(Xc), 1)), Xc]).astype(np.float64)
        B = np.hstack([np.ones((len(Xq), 1)), Xq]).astype(np.float64)
        y = yc.astype(np.float64)
        prec = A.T @ A + np.eye(A.shape[1]) / self.v0
        V = np.linalg.inv(prec)
        m = V @ (A.T @ y)
        a = self.a0 + len(y) / 2
        b = self.b0 + 0.5 * (y @ y - m @ prec @ m)
        loc = B @ m
        scale = np.sqrt(max(b, 1e-12) / a * (1 + np.einsum("ij,jk,ik->i", B, V, B)))
        return loc[:, None] + scale[:, None] * student_t.ppf(TAU, 2 * a)[None, :]


def _sample(q: np.ndarray, rng: np.random.Generator) -> float:
    """One draw from a predictive given by its quantiles at TAU (inverse-CDF interpolation)."""
    return float(np.interp(rng.uniform(), TAU, q))


def _cdf(q: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """CDF of each row of quantiles ``q`` (Q, 999) at per-row points ``pts`` (Q, P)."""
    eps = 1e-9 * np.arange(q.shape[1])
    return np.stack(
        [np.interp(pts[i], q[i] + eps, TAU, left=0.0, right=1.0) for i in range(len(q))]
    )


def _moments(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return q.mean(1), q.std(1)


def run_unit(
    rule,
    Xc: np.ndarray,
    yc: np.ndarray,
    Xq: np.ndarray,
    yq: np.ndarray,
    M: int,
    k: int,
    rng: np.random.Generator,
) -> list[dict]:
    """Run M resampling chains of k steps for one context; return per-step statistics.

    Args:
        rule: Predictive rule ``(Xc, yc, Xq) -> quantiles (len(Xq), 999)``.
        Xc: Context features (n, d).
        yc: Context targets (n,).
        Xq: Query features (Q, d).
        yq: Query targets (Q,) (only for the sanity CRPS of F_n).
        M: Chains.
        k: Steps per chain.
        rng: Random generator (x' indices and y' draws).

    Returns:
        One dict of statistics per step j = 1..k.
    """
    from tabzz.losses.crps import crps_scorer

    n, Q = len(Xc), len(Xq)
    xi = rng.integers(0, n, size=(M, k))
    q_all = rule(Xc, yc, np.vstack([Xq, Xc[xi[:, 0]]]))
    q0 = q_all[:Q]
    mu0, sd0 = _moments(q0)
    sd0 = np.maximum(sd0, 1e-9)
    edges = np.stack([np.interp(_EDGES, TAU, q0[i]) for i in range(Q)])
    lo, hi = q0[:, 0], q0[:, -1]
    w = hi - lo
    grid = np.linspace(lo - 2 * w, hi + 2 * w, _GRID, axis=1)
    F0_grid = _cdf(q0, grid)
    crps0_q = crps_scorer(q0, yq, TAU)
    crps0 = float(crps0_q.mean())
    pit = np.array([np.interp(yq[i], q0[i], TAU, left=0.0, right=1.0) for i in range(Q)])
    step_ind = (grid >= yq[:, None]).astype(float)

    cdf_edges = np.zeros((k, Q, len(_EDGES)))
    cdf_grid = np.zeros((k, Q, _GRID))
    cdf_grid_sq = np.zeros((k, Q, _GRID))
    means = np.zeros((k, M, Q))
    sds = np.zeros((k, M, Q))
    for m in range(M):
        Xa, ya = Xc, yc
        y_new = _sample(q_all[Q + m], rng)
        for j in range(k):
            Xa = np.vstack([Xa, Xc[xi[m, j]][None]])
            ya = np.append(ya, np.float32(y_new))
            Xt = Xq if j == k - 1 else np.vstack([Xq, Xc[xi[m, j + 1]][None]])
            q = rule(Xa, ya, Xt)
            qq = q[:Q]
            means[j, m], sds[j, m] = _moments(qq)
            cdf_edges[j] += _cdf(qq, edges)
            Fg = _cdf(qq, grid)
            cdf_grid[j] += Fg
            cdf_grid_sq[j] += Fg**2
            if j < k - 1:
                y_new = _sample(q[Q], rng)

    from scipy.stats import spearmanr

    out = []
    dy = grid[:, 1] - grid[:, 0]
    crps0_grid = ((F0_grid - step_ind) ** 2).sum(1) * dy
    for j in range(k):
        Fe = cdf_edges[j] / M
        mass = np.diff(np.concatenate([np.zeros((Q, 1)), Fe, np.ones((Q, 1))], axis=1), axis=1)
        tv = 0.5 * np.abs(mass - 0.05).sum(1)
        cram = ((F0_grid - cdf_grid[j] / M) ** 2).sum(1) * dy / sd0
        cm = means[j].mean(0)
        drift = (cm - mu0) / sd0
        se = np.maximum(means[j].std(0, ddof=1) / np.sqrt(M), 1e-12)
        t = (cm - mu0) / se
        mix_sd = np.sqrt((sds[j] ** 2).mean(0) + means[j].var(0))
        # CRPS is convex in F, so a mixture of M draws is inflated by Var/M; remove it unbiasedly.
        Fbar = cdf_grid[j] / M
        s2 = np.maximum(cdf_grid_sq[j] - M * Fbar**2, 0.0) / (M - 1)
        d = (((Fbar - step_ind) ** 2 - s2 / M).sum(1)) * dy - crps0_grid
        d_se = max(d.std(ddof=1) / np.sqrt(Q), 1e-12)
        out.append(
            {
                "step": j + 1,
                "tv": float(tv.mean()),
                "cramer": float(cram.mean()),
                "drift": float(drift.mean()),
                "abs_drift": float(np.abs(drift).mean()),
                "abs_t": float(np.abs(t).mean()),
                "frac_t": float((np.abs(t) > 2.64).mean()),
                "spread": float(np.log(mix_sd / sd0).mean()),
                "epi": float((sds[j].mean(0) / sd0).mean()),
                "crps0": crps0,
                "dcrps": float(d.mean() / max(crps0_grid.mean(), 1e-12)),
                "dcrps_t": float(d.mean() / d_se),
                "rho_crps": float(spearmanr(tv, crps0_q / sd0)[0]),
                "rho_pit": float(spearmanr(tv, np.abs(pit - 0.5))[0]),
            }
        )
    return out


def _units(args) -> tuple[list, object]:
    from experiments.tabarena.run import select_eval_specs
    from tabzz.eval.tabarena import BeyondArenaSource
    from tabzz.eval.tabarena.beyondarena import EVAL_EXCLUDE

    src = BeyondArenaSource(max_instances=args.max_instances, task_types=("random",))
    specs = select_eval_specs(src.list_regression_tasks(), "all", exclude=EVAL_EXCLUDE)
    specs = [s for s in specs if args.max_features is None or s.n_features <= args.max_features]
    ctxs = [int(c) for c in args.ctx.split(",")]
    units = [(s, n, r) for s in specs for n in ctxs for r in range(args.reps)]
    return units[args.shard :: args.num_shards], src


def run(args) -> None:
    """Run this shard's work units and append results to ``<out>/shard<i>.jsonl``."""
    from tabzz.eval.tabarena.pipeline import preprocess_split

    units, src = _units(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"shard{args.shard}.jsonl"
    done = set()
    for f in out.glob("shard*.jsonl"):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            done.add((r["task"], r["n"], r["rep"], r["rule"]))
    rules = [TabICLRule(args.device, args.estimators, args.amp)]
    rules += [BLRRule()] if args.null else []

    cache: dict[int, object] = {}
    t0 = time.perf_counter()
    for u, (spec, n, rep) in enumerate(units):
        if spec.task_id not in cache:
            cache.clear()
            cache[spec.task_id] = src.load_task(spec.task_id)
        td = cache[spec.task_id]
        ok = np.flatnonzero(np.isfinite(td.y))
        if len(ok) < n + args.queries:
            print(f"skip {spec.name} n={n}: {len(ok)} rows", flush=True)
            continue
        rng = np.random.default_rng([args.seed, spec.task_id, n, rep])
        idx = rng.permutation(ok)
        ctx, qry = idx[:n], idx[n : n + args.queries]
        X, y, _ = preprocess_split(td.X, td.y, td.categorical_mask, ctx)
        for rule in rules:
            if (spec.name, n, rep, rule.name) in done:
                continue
            t1 = time.perf_counter()
            rows = run_unit(
                rule,
                X[ctx],
                y[ctx],
                X[qry],
                y[qry],
                args.chains,
                args.steps,
                np.random.default_rng([args.seed, spec.task_id, n, rep, 1]),
            )
            with path.open("a") as f:
                for r in rows:
                    f.write(
                        json.dumps(
                            {
                                "task": spec.name,
                                "n": n,
                                "rep": rep,
                                "rule": rule.name,
                                "d": int(X.shape[1]),
                                **r,
                            }
                        )
                        + "\n"
                    )
            s1 = next(r for r in rows if r["step"] == 1)
            print(
                f"[{u + 1}/{len(units)}] {spec.name[:28]:<28} n={n:<5} rep={rep} "
                f"{rule.name:<6} tv1={s1['tv']:.4f} tvk={rows[-1]['tv']:.4f} "
                f"driftk={rows[-1]['drift']:+.3f} {time.perf_counter() - t1:.0f}s "
                f"(total {time.perf_counter() - t0:.0f}s)",
                flush=True,
            )


def report(args) -> None:
    """Aggregate all shard files: rule × n × step medians, then per-task TabICL vs null."""
    rows = [
        json.loads(line)
        for p in sorted(Path(args.out).glob("shard*.jsonl"))
        for line in p.read_text().splitlines()
    ]
    if not rows:
        print("no results")
        return
    import pandas as pd

    df = pd.DataFrame(rows)
    steps = sorted({1, 2, 5, df["step"].max()} & set(df["step"]))
    cols = ["tv", "cramer", "drift", "abs_drift", "abs_t", "frac_t", "spread", "epi"]
    cols += [c for c in ("dcrps", "dcrps_t", "rho_crps", "rho_pit") if c in df]
    per_task = df.groupby(["rule", "n", "step", "task"])[cols].mean().reset_index()
    pd.set_option("display.width", 200)
    print(f"{per_task['task'].nunique()} tasks; medians over tasks (rep-averaged)\n")
    agg = per_task[per_task["step"].isin(steps)].groupby(["rule", "n", "step"])[cols].median()
    print(agg.round(4).to_string())
    k = df["step"].max()
    for n in sorted(df["n"].unique()):
        sub = per_task[(per_task["n"] == n) & (per_task["step"].isin([1, k]))]
        wide = sub.pivot_table(index="task", columns=["rule", "step"], values="tv")
        print(f"\nTV per task, n={n} (columns rule/step)\n{wide.round(4).to_string()}")
    if "dcrps" in df:
        print("\n(a) mixture vs F_n CRPS, (b) per-query gap~error; share of units, by rule/n/step:")
        for (rule, n, st), g in df[df.step.isin(steps)].groupby(["rule", "n", "step"]):
            print(
                f"  {rule:<6} n={n:<5} step={st:<3} dcrps<0 {(g.dcrps < 0).mean():>4.0%} "
                f"(t<-2 {(g.dcrps_t < -2).mean():>4.0%}, "
                f"t>2 {(g.dcrps_t > 2).mean():>4.0%})  "
                f"rho_crps>0 {(g.rho_crps > 0).mean():>4.0%}  "
                f"rho_pit>0 {(g.rho_pit > 0).mean():>4.0%}"
            )
    if {"tabicl", "blr"} <= set(df["rule"]):
        from scipy.stats import wilcoxon

        for n in sorted(df["n"].unique()):
            for st in (1, k):
                at = per_task[(per_task.n == n) & (per_task.step == st)]
                a, b = at[at.rule == "tabicl"], at[at.rule == "blr"]
                m = a.merge(b, on="task", suffixes=("_t", "_b"))
                if len(m) >= 5:
                    p = wilcoxon(m["tv_t"], m["tv_b"]).pvalue
                    print(
                        f"n={n} step={st}: TabICL TV > null on "
                        f"{(m['tv_t'] > m['tv_b']).mean():.0%} of {len(m)} tasks "
                        f"(Wilcoxon p={p:.2g})"
                    )


def main() -> None:
    """Parse arguments; run a shard or report."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--out", default="runs/martingale")
    p.add_argument("--report", action="store_true")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--ctx", default="64,256,1024")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--queries", type=int, default=128)
    p.add_argument("--chains", type=int, default=64)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--estimators", type=int, default=8)
    p.add_argument("--max-instances", type=int, default=10000)
    p.add_argument(
        "--max-features",
        type=int,
        default=200,
        help="Skip wider tasks (CPU-bound refits; qsar_tid_11 has 1024 features).",
    )
    p.add_argument("--no-null", dest="null", action="store_false")
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--amp",
        choices=["auto", "on", "off"],
        default="auto",
        help="TabICL mixed precision; 'auto' turns it on at n >= 1024 rows.",
    )
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    report(args) if args.report else run(args)


if __name__ == "__main__":
    main()
