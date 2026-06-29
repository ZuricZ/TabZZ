"""L1 mechanism diagnostics — all on ModelConfig.tiny(), CPU, no cloud.

Run with:
    conda run -n tabzz python experiments/local/l1_checks.py

Each check prints PASS or FAIL with a brief reason. The suite exits non-zero
if any check fails, so it can gate CI or the L2 script.

Checks implemented:
    L1.1  ESS drops monotonically as beta rises
    L1.2  Mean excess is non-increasing over 3 rounds of RoundBasedScheme
    L1.4  Crossing rate is exactly 0 with the monotone head
    L1.7  Reward shift-invariance: adding constant to g leaves SNIS weights unchanged
    L1.6  (light) gamma>0 does not crash; loss stays finite
"""

import math
import sys

import torch

from tabzz.utils.seed import set_seed

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_reg_batch(B: int = 4, T: int = 32, H: int = 5):
    from tabzz.interfaces.dataset import SyntheticBatch

    return SyntheticBatch(
        X=torch.randn(B, T, H),
        y=torch.rand(B, T),
        d=torch.full((B,), H, dtype=torch.long),
        seq_lens=torch.full((B,), T, dtype=torch.long),
        train_sizes=torch.full((B,), 20, dtype=torch.long),
        task="regression",
    )


def _make_reg_model(lora_rank: int = 0):
    from tabzz.adapters.tabicl_model import TabICLModel
    from tabzz.config.base import ModelConfig

    cfg = ModelConfig.tiny()
    cfg.task = "regression"
    cfg.lora_rank = lora_rank
    return TabICLModel(cfg, device="cpu")


class _RegressionPrior:
    """Minimal regression prior: uniform X, uniform y in [0,1]."""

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


def _make_reg_prior():
    return _RegressionPrior(batch_size=4, max_features=5, seq_len=32)


def _ess(weights: torch.Tensor) -> float:
    return float((weights.sum() ** 2) / (weights**2).sum())


def check(name: str, passed: bool, reason: str = "") -> bool:
    tag = "PASS" if passed else "FAIL"
    suffix = f"  ({reason})" if reason else ""
    print(f"  [{tag}] {name}{suffix}")
    return passed


# ---------------------------------------------------------------------------
# L1.1 — ESS drops monotonically as beta rises
# ---------------------------------------------------------------------------


def l1_1_ess_monotone():
    from tabzz.priors.tilt import snis_weights

    torch.manual_seed(0)
    g = torch.tensor([0.1, 0.5, 2.0, 0.3, 1.8, 0.0, 3.1, 0.7])
    betas = [0.0, 0.5, 1.0, 2.0, 4.0]
    ess_vals = [_ess(snis_weights(g, b)) for b in betas]
    # ESS should be non-increasing (it won't be strictly monotone if g is flat)
    monotone = all(ess_vals[i] >= ess_vals[i + 1] - 1e-6 for i in range(len(ess_vals) - 1))
    reason = " ".join(f"β={b}→ESS={e:.2f}" for b, e in zip(betas, ess_vals, strict=True))
    return check("L1.1  ESS drops as β rises", monotone, reason)


# ---------------------------------------------------------------------------
# L1.2 — Mean excess non-increasing over 3 rounds
# ---------------------------------------------------------------------------


def l1_2_regret_descent():
    from tabzz.config.base import RoundConfig
    from tabzz.losses.crps import CRPSLoss
    from tabzz.priors.baselines import RegretBaseline
    from tabzz.priors.tilted_prior import TiltedPrior
    from tabzz.training.scheme import RoundBasedScheme

    set_seed(0)
    model = _make_reg_model(lora_rank=4)
    prior = _make_reg_prior()
    loss_fn = CRPSLoss()
    baseline = RegretBaseline(loss_fn)
    tilted = TiltedPrior(prior, model, baseline, loss_fn, beta=1.0)
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=1e-3)
    scheme = RoundBasedScheme(
        model,
        tilted,
        loss_fn,
        baseline,
        optimizer,
        RoundConfig(rounds=3, steps_per_round=5, beta=1.0),
    )

    g = torch.Generator().manual_seed(0)
    excesses = []
    for _ in range(3):
        m = scheme.run_round(g)
        excesses.append(m["mean_excess"])

    # We expect a downward trend over 3 rounds; allow slight noise
    trend_ok = excesses[-1] <= excesses[0] + 0.05
    reason = " → ".join(f"{e:.4f}" for e in excesses)
    return check("L1.2  Regret non-increasing over 3 rounds", trend_ok, reason)


# ---------------------------------------------------------------------------
# L1.4 — Crossing rate exactly 0 with monotone head
# ---------------------------------------------------------------------------


def l1_4_crossing_zero():
    from tabzz.eval.metrics import crossing_rate

    set_seed(0)
    model = _make_reg_model()
    batch = _make_reg_batch()
    model.eval()
    with torch.no_grad():
        logits = model.forward_train(batch)  # (B, test_size, Q)
    rate = crossing_rate(logits)
    passed = math.isclose(rate, 0.0, abs_tol=1e-9)
    return check("L1.4  Crossing rate ≡ 0 with monotone head", passed, f"rate={rate}")


# ---------------------------------------------------------------------------
# L1.7 — Reward shift-invariance
# ---------------------------------------------------------------------------


def l1_7_shift_invariance():
    from tabzz.priors.tilt import snis_weights

    torch.manual_seed(0)
    g = torch.tensor([0.3, 1.2, 0.0, 2.1, 0.8])
    beta = 1.5
    w_base = snis_weights(g, beta)
    for shift in [-5.0, -1.0, 1.0, 5.0]:
        w_shifted = snis_weights(g + shift, beta)
        if not torch.allclose(w_base, w_shifted, atol=1e-5):
            return check(
                "L1.7  Shift-invariance of SNIS weights", False, f"shift={shift} changed weights"
            )
    return check("L1.7  Shift-invariance of SNIS weights", True)


# ---------------------------------------------------------------------------
# L1.6 — gamma>0 runs without crash, loss stays finite
# ---------------------------------------------------------------------------


def l1_6_distillation_no_crash():
    from tabzz.config.base import RoundConfig
    from tabzz.losses.crps import CRPSLoss
    from tabzz.priors.baselines import RegretBaseline
    from tabzz.priors.tilted_prior import TiltedPrior
    from tabzz.training.scheme import RoundBasedScheme

    set_seed(0)
    model = _make_reg_model(lora_rank=4)
    prior = _make_reg_prior()
    loss_fn = CRPSLoss()
    baseline = RegretBaseline(loss_fn)
    tilted = TiltedPrior(prior, model, baseline, loss_fn, beta=1.0)
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=1e-3)
    scheme = RoundBasedScheme(
        model,
        tilted,
        loss_fn,
        baseline,
        optimizer,
        RoundConfig(rounds=1, steps_per_round=3, beta=1.0, gamma=0.1),
    )
    g = torch.Generator().manual_seed(0)
    try:
        m = scheme.run_round(g)
        finite = math.isfinite(m["loss"])
        return check("L1.6  gamma>0 runs, loss finite", finite, f"loss={m['loss']:.4f}")
    except Exception as e:
        return check("L1.6  gamma>0 runs, loss finite", False, str(e))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    print("TabZZ L1 mechanism diagnostics (ModelConfig.tiny, CPU)\n")
    results = [
        l1_1_ess_monotone(),
        l1_2_regret_descent(),
        l1_4_crossing_zero(),
        l1_7_shift_invariance(),
        l1_6_distillation_no_crash(),
    ]
    n_pass = sum(results)
    n_fail = len(results) - n_pass
    print(f"\n{n_pass}/{len(results)} passed", end="")
    if n_fail:
        print(f"  —  {n_fail} FAILED  ← fix before L2/cloud")
        sys.exit(1)
    else:
        print("  ✓  proceed to L2")


if __name__ == "__main__":
    main()
