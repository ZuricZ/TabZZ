import numpy as np
import torch

from tabzz.config.base import LearnableHPConfig, PriorConfig
from tabzz.priors.learnable_hp_prior import LearnableHPPrior


def test_sample_sanitizes_nonfinite_generated_data(monkeypatch):
    """A dataset generator that emits NaN/inf must not leak non-finite values
    into the batch — phi drift can make the MLPSCM explode."""
    prior = LearnableHPPrior(
        cfg=LearnableHPConfig(),
        prior_cfg=PriorConfig(batch_size=3, max_features=6, max_seq_len=32, task="regression"),
        device="cpu",
    )

    import tabzz.priors.learnable_hp_prior as mod

    def _bad_gen(*args, **kwargs):
        T, H = 32, 6
        X = torch.randn(T, H)
        y = torch.randn(T)
        y[0] = float("nan")
        y[1] = float("inf")
        X[2, 0] = float("-inf")
        return X, y, torch.tensor(H)

    monkeypatch.setattr(mod, "generate_scm_dataset", _bad_gen)
    g = torch.Generator().manual_seed(0)
    batch = prior.sample(3, generator=g)
    assert torch.isfinite(batch.X).all()
    assert torch.isfinite(batch.y).all()
