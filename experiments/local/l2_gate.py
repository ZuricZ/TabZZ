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


def _train_round(cfg, model, prior, loss_fn, baseline, seed: int):
    from tabzz.priors.tilted_prior import TiltedPrior
    from tabzz.training.scheme import RoundBasedScheme

    rc = cfg.round_cfg
    tilted = TiltedPrior(prior, model, baseline, loss_fn, beta=rc.beta)
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=cfg.training_cfg.lr)
    scheme = RoundBasedScheme(
        model, tilted, loss_fn, baseline, optimizer, rc,
        grad_clip=cfg.training_cfg.gradient_clipping,
    )
    g = torch.Generator().manual_seed(seed)
    for rnd in range(rc.rounds):
        m = scheme.run_round(g)
        # ess_frac near 1.0 => weights ~uniform => tilt is NOT biting (the failure
        # mode we keep hitting); near 1/B => fully concentrated on hard datasets.
        log(f"    round {rnd+1}/{rc.rounds}  loss={m['loss']:.4f}  "
            f"excess={m['mean_excess']:.4f}  beta={m['beta']:.2f}  "
            f"ess_frac={m.get('ess_frac', float('nan')):.3f}")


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
    parser.add_argument("--eval-batches", type=int, default=8,
                        help="Holdout batches for evaluation")
    parser.add_argument("--mock", action="store_true",
                        help="Use the structureless random prior (fast plumbing "
                             "check only; tilt vs uniform is vacuous).")
    parser.add_argument("--max-seconds", type=float, default=600.0,
                        help="Hard wall-clock budget; abort gracefully if exceeded.")
    parser.add_argument("--ess-target", type=float, default=0.5,
                        help="Target ESS fraction for S1.A; beta auto-scales to hit "
                             "it (so the tilt concentrates regardless of excess scale).")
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
            print(f"\n  *** ABORTED — exceeded --max-seconds={args.max_seconds:.0f}s "
                  f"at '{phase}' ({elapsed:.0f}s). Re-run with fewer --eval-batches "
                  f"or --mock. ***")
            sys.exit(2)

    print("=" * 60)
    print(f"L2 gate: tilt vs uniform control (tiny model){'  [MOCK]' if args.mock else ''}")
    print(f"budget={args.max_seconds:.0f}s  eval_batches={args.eval_batches}  device={device}")
    print("=" * 60)

    # ---- Phase 0: baseline model (θ₀) ----
    print("\n[0] Computing baseline regret (θ₀) on holdout …")
    set_seed(seed)
    cfg0, model0, prior0, loss_fn0, baseline0 = _build("headline_tiny", device, args.mock)
    base_regret = _eval_regret(model0, prior0, loss_fn0, baseline0,
                               args.eval_batches, seed=seed + 100)
    median_regret = base_regret.median().item()
    tilted_mask = base_regret > median_regret   # high-regret = tilted region
    # The spread is the diagnostic: std≈0 means uniform regret => the tilt has
    # nothing to concentrate on and S1.A will match S1.B regardless of beta.
    log(f"    regret dist: min={base_regret.min():.3f} med={median_regret:.3f} "
        f"mean={base_regret.mean():.3f} max={base_regret.max():.3f} "
        f"std={base_regret.std():.3f}")
    log(f"    median regret={median_regret:.4f}  "
        f"tilted={tilted_mask.sum().item()}  bulk={(~tilted_mask).sum().item()}")

    # Also record θ₀ CRPS as the no-regression reference
    base_crps = _eval_crps(model0, prior0, loss_fn0, args.eval_batches, seed=seed + 100)
    _check_budget("phase 0")

    # ---- Phase 1: train S1.A (tilted) ----
    print("\n[S1.A] Training headline_tiny (ESS-targeted tilt, GBDT regret reward) …")
    set_seed(seed)
    cfg_a, model_a, prior_a, loss_fn_a, baseline_a = _build("headline_tiny", device, args.mock)
    # ESS-targeting: at small excess, fixed beta=1 leaves weights ~uniform
    # (ess_frac~1). Solve beta each round to hit --ess-target so the tilt actually
    # concentrates on the high-regret datasets.
    cfg_a.round_cfg.beta_mode = "ess"
    cfg_a.round_cfg.ess_target_frac = args.ess_target
    _train_round(cfg_a, model_a, prior_a, loss_fn_a, baseline_a, seed=seed)
    _check_budget("S1.A train")

    # ---- Phase 2: train S1.B (uniform) ----
    print("\n[S1.B] Training uniform_control_tiny (beta=0, no tilt) …")
    set_seed(seed)
    cfg_b, model_b, prior_b, loss_fn_b, baseline_b = _build("uniform_control_tiny", device, args.mock)
    _train_round(cfg_b, model_b, prior_b, loss_fn_b, baseline_b, seed=seed)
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

    print(f"  Crit 1  tilt < uniform on tilted region: "
          f"{crps_a_tilt:.4f} < {crps_b_tilt:.4f} → {'PASS' if crit1 else 'FAIL'}")
    print(f"  Crit 2  tilt ≤ θ₀·1.02 on bulk:          "
          f"{crps_a_bulk:.4f} ≤ {base_bulk * 1.02:.4f} → {'PASS' if crit2 else 'FAIL'}")

    if crit1 and crit2:
        print("\n  *** GO — proceed to cloud (Stage 0 smoke first) ***")
    else:
        print("\n  *** NO-GO — mechanism broken, do not rent GPU ***")
        print("      Diagnose: check ESS values, beta, regret baseline quality.")
        sys.exit(1)


if __name__ == "__main__":
    main()
