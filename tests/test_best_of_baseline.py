"""Tests for the best-of-baselines reference (RTFM-style regret)."""

import torch

from tabzz.losses.registry import make_loss
from tabzz.priors.baselines import make_baseline
from tabzz.priors.baselines.base import Baseline
from tabzz.priors.baselines.best_of import BestOfBaseline


class _Const(Baseline):
    def __init__(self, vals, valid=None):
        self.vals = torch.tensor(vals)
        self.valid = None if valid is None else torch.tensor(valid)

    def __call__(self, batch):
        if self.valid is not None:
            self.last_valid = self.valid
        return self.vals


def test_best_of_takes_elementwise_min():
    b = BestOfBaseline([_Const([0.3, 0.1]), _Const([0.2, 0.4])])
    assert torch.allclose(b(None), torch.tensor([0.2, 0.1]))
    assert b.last_valid.all()


def test_best_of_ignores_invalid_component():
    b = BestOfBaseline([_Const([0.05, 0.3], valid=[False, True]), _Const([0.2, 0.4])])
    out = b(None)
    assert torch.allclose(out, torch.tensor([0.2, 0.3]))
    assert b.last_valid.tolist() == [True, True]


def test_best_of_all_invalid_marks_invalid():
    b = BestOfBaseline([_Const([0.1], valid=[False]), _Const([0.2], valid=[False])])
    b(None)
    assert b.last_valid.tolist() == [False]


def test_factory_builds_regret_best():
    loss = make_loss("crps", num_quantiles=999)
    b = make_baseline("regret_best", loss)
    assert isinstance(b, BestOfBaseline)
    assert len(b.baselines) == 2
    assert b.requires_proper_loss
