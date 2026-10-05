import numpy as np
import torch

from tabzz.adapters.upstream_hp import sample_upstream_hp_dicts


def test_hp_diversity_and_ranges():
    """F6: the tabicl prior used hp_dict={} (one fixed SCM). Upstream sampling varies HPs."""
    hps = sample_upstream_hp_dicts(200, group_size=4)
    for name in ("noise_std", "init_std", "num_layers"):
        vals = np.array([float(h[name]) for h in hps])
        assert np.isfinite(vals).all() and vals.var() > 0, name
    assert all(h["tree_model"] in ("xgboost", "extra_trees") for h in hps)


def test_tabicl_prior_regression_uses_sampled_hps():
    from tabzz.adapters.tabicl_prior import TabICLPrior
    from tabzz.config.base import PriorConfig

    p = TabICLPrior(PriorConfig(task="regression", batch_size=4, max_seq_len=32, max_features=5))
    b = p.sample(4, generator=torch.Generator().manual_seed(0))
    assert len(p.last_hps) == 4 and len({round(float(h["noise_std"]), 8) for h in p.last_hps}) > 1
    assert torch.isfinite(b.y).all() and 0.0 <= p.last_rejection_rate <= 1.0
