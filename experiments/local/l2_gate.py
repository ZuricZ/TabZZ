"""L2 go/no-go gate — tilt vs uniform control at matched compute, tiny model.

Run with:
    conda run -n tabzz python experiments/local/l2_gate.py [--steps N] [--rounds R]

Trains two tiny models from the same random init:
    S1.A_tiny  headline_tiny  (tilted CRPS, beta=1, GBDT regret reward)
    S1.B_tiny  uniform_tiny   (same rounds/steps, beta=0 → uniform weights)

Evaluates both on a synthetic holdout, split into:
    tilted region  — datasets where the baseline model had high regret (>median)
    bulk           — the rest

GO criteria (print GO / NO-GO):
    1. tilt CRPS < uniform CRPS on tilted region
    2. tilt CRPS <= baseline CRPS * 1.02 on bulk (≤2% regression allowed)
"""

import argparse
import math
import sys
import time

import torch

from tabzz.utils.seed import set_seed

_T0 = time.perf_counter()


def log(msg: str = "") -> None:
    """Timestamped, flushed progress line — visible even if a later step hangs."""
    print(f"[t+{time.perf_counter() - _T0:6.1f}s] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Build components from config name
# ---------------------------------------------------------------------------


class _RegressionPrior:
    """Fast random-data prior (no SCM) — a vacuous fallback behind --mock.

    Generates structureless torch.rand targets, so regret is uniform across
    datasets and the tilt has nothing to concentrate on. Useful only for a fast
    plumbing check; the real go/no-go uses TabICLPrior(task="regression").
    """

    def __init__(self, batch_size: int = 4, max_features: int = 5, seq_len: int = 32):
        self.batch_size = batch_size
        self._H = max_features
        self._T = seq_len

    def sample(self, batch_size: int, *, generator: torch.Generator):
        from tabzz.interfaces.dataset import SyntheticBatch

        B, T, H = batch_size, self._T, self._H
        N = T // 2
        return SyntheticBatch(
            X=torch.rand(B, T, H, generator=generator),
            y=torch.rand(B, T, generator=generator),
            d=torch.full((B,), H, dtype=torch.long),
            seq_lens=torch.full((B,), T, dtype=torch.long),
            train_sizes=torch.full((B,), N, dtype=torch.long),
            task="regression",
        )


def _build(cfg_name: str, device: str, use_mock: bool = False):
    from experiments.paper1.configs import CONFIGS
    from tabzz.adapters.tabicl_model import TabICLModel
    from tabzz.adapters.tabicl_prior import TabICLPrior
    from tabzz.losses.registry import make_loss
    from tabzz.priors.baselines import make_baseline

    cfg = CONFIGS[cfg_name]
    model = TabICLModel(cfg.model_cfg, device=device)
    if use_mock:
        prior = _RegressionPrior(
            batch_size=cfg.prior_cfg.batch_size,
            seq_len=cfg.prior_cfg.max_seq_len,
        )
    else:
        # Real structured regression prior (cfg.prior_cfg.task == "regression").
        prior = TabICLPrior(cfg.prior_cfg, device=device)
    loss_fn = make_loss(cfg.loss, num_quantiles=cfg.model_cfg.num_quantiles)
    baseline = make_baseline(cfg.reward, loss_fn)
    return cfg, model, prior, loss_fn, baseline


def _build_warmup(device: str, use_mock: bool, seq_len: int = 32):
    """Build a full-rank (lora_rank=0) tiny regression model for warmup pretraining.

    The headline/uniform configs use LoRA r=4 on a *random* base, which has almost
    no skill — so θ₀'s "hard" datasets are just high-variance noise, not
    learnable-but-failed, and the tilt has nothing useful to target. Warming a
    full-rank model first gives θ₀ genuine skill; its base weights are then
    transferred into the LoRA post-training runs (mirrors pretrain -> LoRA).

    seq_len sets the synthetic dataset size. Small datasets (≤~128 rows) are the
    regime where in-context models beat GBDTs (TabPFN thesis), so regret is ~0;
    the graded tilted region (GBDT competitive/winning) needs seq_len ≳ 256.

    Returns:
        (model, prior, loss_fn, baseline) with all params trainable.
    """
    from tabzz.adapters.tabicl_model import TabICLModel
    from tabzz.adapters.tabicl_prior import TabICLPrior
    from tabzz.config.base import ModelConfig, PriorConfig
    from tabzz.losses.registry import make_loss
    from tabzz.priors.baselines import make_baseline

    mcfg = ModelConfig.tiny()
    mcfg.task = "regression"
    mcfg.lora_rank = 0  # full-rank: the model can actually learn
    model = TabICLModel(mcfg, device=device)
    pcfg = PriorConfig(task="regression", batch_size=2, max_seq_len=seq_len)
    prior = (
        _RegressionPrior(batch_size=pcfg.batch_size, seq_len=seq_len)
        if use_mock
        else TabICLPrior(pcfg, device=device)
    )
    loss_fn = make_loss("crps", num_quantiles=mcfg.num_quantiles)
    baseline = make_baseline("regret", loss_fn)
    return model, prior, loss_fn, baseline


def _train(model, prior, loss_fn, baseline, rc, lr, grad_clip, seed, label):
    """Run RoundBasedScheme for rc.rounds, logging per-round diagnostics."""
    from tabzz.priors.tilted_prior import TiltedPrior
    from tabzz.training.scheme import RoundBasedScheme

    tilted = TiltedPrior(prior, model, baseline, loss_fn, beta=rc.beta)
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=lr)
    scheme = RoundBasedScheme(model, tilted, loss_fn, baseline, optimizer, rc, grad_clip=grad_clip)
    g = torch.Generator().manual_seed(seed)
    for rnd in range(rc.rounds):
        m = scheme.run_round(g)
        # ess_frac near 1.0 => weights ~uniform => tilt is NOT biting; near 1/B =>
        # fully concentrated on the high-regret datasets.
        log(
            f"    {label} round {rnd + 1}/{rc.rounds}  loss={m['loss']:.4f}  "
            f"excess={m['mean_excess']:.4f}  beta={m['beta']:.2f}  "
            f"ess_frac={m.get('ess_frac', float('nan')):.3f}"
        )


# ---------------------------------------------------------------------------
# Evaluation on synthetic holdout
# ---------------------------------------------------------------------------


def _eval_crps(model, prior, loss_fn, n_batches: int, seed: int) -> torch.Tensor:
    """Return per-dataset CRPS on n_batches × batch_size synthetic datasets."""
    batch_size = prior.batch_size
    g = torch.Generator().manual_seed(seed)
    all_losses = []
    model.eval()
    with torch.no_grad():
        for b in range(n_batches):
            batch = prior.sample(batch_size, generator=g)
            logits = model.forward_train(batch)
            losses = loss_fn(logits, batch)  # (B,)
            all_losses.append(losses.cpu())
            log(f"      crps eval batch {b + 1}/{n_batches}")
    return torch.cat(all_losses)  # (n_batches * B,)


def _eval_regret(model, prior, loss_fn, baseline, n_batches: int, seed: int) -> torch.Tensor:
    """Return per-dataset regret on n_batches × B datasets."""
    batch_size = prior.batch_size
    g = torch.Generator().manual_seed(seed)
    all_regret = []
    model.eval()
    with torch.no_grad():
        for b in range(n_batches):
            batch = prior.sample(batch_size, generator=g)
            logits = model.forward_train(batch)
            losses = loss_fn(logits, batch).cpu()
            ref = baseline(batch).cpu()
            all_regret.append((losses - ref).clamp(min=0.0))
            log(f"      regret eval batch {b + 1}/{n_batches}")
    return torch.cat(all_regret)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="L2 go/no-go gate")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--eval-batches", type=int, default=8, help="Holdout batches for evaluation"
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use the structureless random prior (fast plumbing "
        "check only; tilt vs uniform is vacuous).",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=600.0,
        help="Hard wall-clock budget; abort gracefully if exceeded.",
    )
    parser.add_argument(
        "--ess-target",
        type=float,
        default=0.5,
        help="Target ESS fraction for S1.A; beta auto-scales to hit "
        "it (so the tilt concentrates regardless of excess scale).",
    )
    parser.add_argument(
        "--warmup-rounds",
        type=int,
        default=8,
        help="Full-rank uniform pretraining rounds to give θ₀ real "
        "skill (so its regret reflects learnable-but-failed "
        "datasets, not just noise). 0 disables (untrained θ₀).",
    )
    parser.add_argument(
        "--post-rounds", type=int, default=4, help="LoRA post-training rounds for S1.A / S1.B."
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=256,
        help="Synthetic dataset size. Regret is graded (GBDT "
        "competitive) only at larger sizes; ≤128 is the "
        "regime where in-context models beat GBDTs (~0 regret).",
    )
    args = parser.parse_args()

    # Line-buffer stdout so progress is visible mid-run (a buffered hang shows
    # nothing — that is how the earlier all-night run looked silent).
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass

    device = args.device
    seed = args.seed
    t_start = time.perf_counter()

    def _check_budget(phase: str) -> None:
        elapsed = time.perf_counter() - t_start
        print(f"    [t+{elapsed:.0f}s]")
        if elapsed > args.max_seconds:
            print(
                f"\n  *** ABORTED — exceeded --max-seconds={args.max_seconds:.0f}s "
                f"at '{phase}' ({elapsed:.0f}s). Re-run with fewer --eval-batches "
                f"or --mock. ***"
            )
            sys.exit(2)

    print("=" * 60)
    print(f"L2 gate: tilt vs uniform control (tiny model){'  [MOCK]' if args.mock else ''}")
    print(f"budget={args.max_seconds:.0f}s  eval_batches={args.eval_batches}  device={device}")
    print("=" * 60)

    import copy

    from tabzz.config.base import RoundConfig

    # ---- Warmup: full-rank uniform pretraining → θ₀ with real skill ----
    print(
        f"\n[warmup] Full-rank uniform pretraining θ₀ "
        f"({args.warmup_rounds} rounds, seq_len={args.seq_len}) …"
    )
    set_seed(seed)
    model0, prior0, loss_fn0, baseline0 = _build_warmup(device, args.mock, args.seq_len)
    if args.warmup_rounds > 0:
        warm_rc = RoundConfig(rounds=args.warmup_rounds, steps_per_round=10, beta=0.0)
        _train(
            model0,
            prior0,
            loss_fn0,
            baseline0,
            warm_rc,
            lr=1e-3,
            grad_clip=1.0,
            seed=seed,
            label="warmup",
        )
    theta0_state = copy.deepcopy(model0.module.state_dict())  # base weights to transfer
    _check_budget("warmup")

    # ---- Phase 0: θ₀ regret + CRPS on holdout → tilted-region mask ----
    print("\n[0] Computing θ₀ regret on holdout …")
    base_regret = _eval_regret(
        model0, prior0, loss_fn0, baseline0, args.eval_batches, seed=seed + 100
    )
    median_regret = base_regret.median().item()
    tilted_mask = base_regret > median_regret  # high-regret = tilted region
    # std≈0 means uniform regret => the tilt has nothing to concentrate on.
    log(
        f"    regret dist: min={base_regret.min():.3f} med={median_regret:.3f} "
        f"mean={base_regret.mean():.3f} max={base_regret.max():.3f} "
        f"std={base_regret.std():.3f}"
    )
    log(
        f"    median regret={median_regret:.4f}  "
        f"tilted={tilted_mask.sum().item()}  bulk={(~tilted_mask).sum().item()}"
    )
    base_crps = _eval_crps(model0, prior0, loss_fn0, args.eval_batches, seed=seed + 100)
    _check_budget("phase 0")

    def _post_train(ess_targeted: bool, label: str):
        """Full-rank post-training from the warmed θ₀ (keys match → clean transfer).

        S1.A (ess_targeted) concentrates the tilt via ESS-targeting; S1.B is the
        uniform control (beta=0). Matched rounds/steps. Full-rank keeps the θ₀
        transfer exact — LoRA vs full is orthogonal to the tilt mechanism this
        gate tests.
        """
        set_seed(seed)
        model, prior, loss_fn, baseline = _build_warmup(device, args.mock, args.seq_len)
        model.module.load_state_dict(theta0_state, strict=True)
        rc = RoundConfig(
            rounds=args.post_rounds,
            steps_per_round=10,
            beta=(1.0 if ess_targeted else 0.0),
            beta_mode=("ess" if ess_targeted else "fixed"),
            ess_target_frac=args.ess_target,
        )
        _train(model, prior, loss_fn, baseline, rc, lr=1e-3, grad_clip=1.0, seed=seed, label=label)
        return model, prior, loss_fn

    # ---- Phase 1: S1.A — ESS-targeted tilt from θ₀ ----
    print("\n[S1.A] Post-training from θ₀ (ESS-targeted tilt, GBDT regret) …")
    model_a, prior_a, loss_fn_a = _post_train(True, "S1.A")
    _check_budget("S1.A train")

    # ---- Phase 2: S1.B — uniform control from θ₀ ----
    print("\n[S1.B] Post-training from θ₀ (beta=0, no tilt) …")
    model_b, prior_b, loss_fn_b = _post_train(False, "S1.B")
    _check_budget("S1.B train")

    # ---- Evaluate ----
    # Use the SAME holdout seed as the regret mask (seed+100) so the tilted-region
    # mask refers to the same datasets being scored — otherwise crit 1 compares on
    # a mismatched subset.
    print("\n[eval] Evaluating on synthetic holdout (mask-aligned seed) …")
    crps_a = _eval_crps(model_a, prior_a, loss_fn_a, args.eval_batches, seed=seed + 100)
    crps_b = _eval_crps(model_b, prior_b, loss_fn_b, args.eval_batches, seed=seed + 100)
    _check_budget("eval")

    # Align mask length to eval output (eval may differ from baseline eval size)
    n = min(len(crps_a), len(tilted_mask))
    crps_a = crps_a[:n]
    crps_b = crps_b[:n]
    base_crps = base_crps[:n]
    mask = tilted_mask[:n]

    # --- Tilted region ---
    crps_a_tilt = crps_a[mask].mean().item()
    crps_b_tilt = crps_b[mask].mean().item()
    base_tilt = base_crps[mask].mean().item()

    # --- Bulk ---
    crps_a_bulk = crps_a[~mask].mean().item() if (~mask).any() else float("nan")
    crps_b_bulk = crps_b[~mask].mean().item() if (~mask).any() else float("nan")
    base_bulk = base_crps[~mask].mean().item() if (~mask).any() else float("nan")

    print(f"\n  {'Metric':<30} {'θ₀ (base)':<14} {'S1.A tilt':<14} {'S1.B uniform'}")
    print(f"  {'CRPS tilted region':<30} {base_tilt:<14.4f} {crps_a_tilt:<14.4f} {crps_b_tilt:.4f}")
    print(f"  {'CRPS bulk':<30} {base_bulk:<14.4f} {crps_a_bulk:<14.4f} {crps_b_bulk:.4f}")

    # ---- GO / NO-GO criteria ----
    print("\n" + "=" * 60)
    crit1 = crps_a_tilt < crps_b_tilt
    crit2 = math.isnan(base_bulk) or crps_a_bulk <= base_bulk * 1.02

    print(
        f"  Crit 1  tilt < uniform on tilted region: "
        f"{crps_a_tilt:.4f} < {crps_b_tilt:.4f} → {'PASS' if crit1 else 'FAIL'}"
    )
    print(
        f"  Crit 2  tilt ≤ θ₀·1.02 on bulk:          "
        f"{crps_a_bulk:.4f} ≤ {base_bulk * 1.02:.4f} → {'PASS' if crit2 else 'FAIL'}"
    )

    if crit1 and crit2:
        print("\n  *** GO — proceed to cloud (Stage 0 smoke first) ***")
    else:
        print("\n  *** NO-GO — mechanism broken, do not rent GPU ***")
        print("      Diagnose: check ESS values, beta, regret baseline quality.")
        sys.exit(1)


if __name__ == "__main__":
    main()
