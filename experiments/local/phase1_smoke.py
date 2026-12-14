# experiments/local/phase1_smoke.py
"""Phase-1 exit smoke (spec §3 exit criterion 2), CPU, tiny configs.

Checks: the reweight arm reaches ESS ≈ 0.5 (or reports saturation), g has
non-zero spread, and the learnable prior's degenerate rejection rate at φ0 is
below 5%.
"""

import torch

from tabzz.adapters.tabicl_model import TabICLModel
from tabzz.config.base import LearnableHPConfig, PriorConfig, SchemeConfig
from tabzz.losses.registry import make_loss
from tabzz.priors.baselines import make_baseline
from tabzz.priors.learnable_hp_prior import LearnableHPPrior
from tabzz.training.scheme import build_scheme
from tabzz.utils.seed import set_seed


def main() -> None:
    """Run 12 steps of the reweight arm on the learnable prior and report."""
    set_seed(0)
    from experiments.paper1.configs import _tiny_model

    model = TabICLModel(_tiny_model(0), device="cpu")
    loss_fn = make_loss("crps", num_quantiles=999)
    prior_cfg = PriorConfig(task="regression", batch_size=8, max_seq_len=64, max_features=8)
    prior = LearnableHPPrior(LearnableHPConfig(), prior_cfg)
    s = build_scheme(
        SchemeConfig(init="scratch", adversary="reweight", reward_refresh_every=4),
        model=model,
        prior=prior,
        loss_fn=loss_fn,
        baseline=make_baseline("regret", loss_fn),
        lr=1e-3,
        learnable_hp_cfg=LearnableHPConfig(),
    )
    g = torch.Generator().manual_seed(0)
    ess, spread, rej = [], [], []
    for _ in range(12):
        m = s.step(g)
        ess.append((m["ess_frac_valid"], m["beta_saturated"]))
        spread.append(float(s._last.excess.max() - s._last.excess.min()))
        rej.append(prior.last_rejection_rate)
    ok_ess = all(abs(e - 0.5) < 0.1 or sat for e, sat in ess)
    ok_spread = max(spread) > 0
    ok_rej = sum(rej) / len(rej) < 0.05
    print(f"ESS≈0.5 or saturated: {ok_ess}  {ess}")
    print(f"g spread > 0:        {ok_spread}  max={max(spread):.4f}")
    print(f"rejection < 5%:      {ok_rej}  mean={sum(rej) / len(rej):.3f}")
    if not (ok_ess and ok_spread and ok_rej):
        raise SystemExit("PHASE-1 SMOKE FAILED")
    print("PHASE-1 SMOKE PASSED")


if __name__ == "__main__":
    main()
