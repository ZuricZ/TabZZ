"""Mid-run checkpoint/resume: a resumed run must equal an uninterrupted one."""

from pathlib import Path

import pytest
import torch

from tabzz.config.base import LearnableHPConfig, SchemeConfig
from tabzz.losses.registry import make_loss
from tabzz.priors.baselines import ProgressBaseline
from tabzz.priors.rewards import RegretReward
from tabzz.training.lr_schedule import lr_multiplier
from tabzz.training.scheme.adversaries import ReinforceHPAdversary, ReweightAdversary
from tabzz.training.scheme.anchors import L2SPAnchor
from tabzz.training.scheme.unified import TrainingScheme
from tabzz.utils.checkpoint import load_training_state, save_training_state
from tests.helpers import RegressionMockPrior, tiny_regression_model


class _PhiPrior(RegressionMockPrior, torch.nn.Module):
    def __init__(self):
        torch.nn.Module.__init__(self)
        RegressionMockPrior.__init__(self, batch_size=4)
        self.phi = torch.nn.ParameterDict({"a_logits": torch.nn.Parameter(torch.zeros(3))})
        self.phi_0 = {"a_logits": torch.zeros(3)}
        self.reparam = False

    def log_prob(self, batch):
        idx = torch.randint(0, 3, (batch.X.shape[0],))
        return torch.log_softmax(self.phi["a_logits"], 0)[idx]


def _build(reinforce: bool = False) -> TrainingScheme:
    torch.manual_seed(0)
    model = tiny_regression_model()
    loss_fn = make_loss("crps", num_quantiles=999)
    reward = RegretReward(loss_fn, ProgressBaseline())
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=1e-3, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: lr_multiplier(
            s, total=8, warmup=2, schedule="cosine", min_frac=0.0, decay_frac=0.2
        ),
    )
    if reinforce:
        prior = _PhiPrior()
        phi_opt = torch.optim.Adam(prior.parameters(), lr=0.05, weight_decay=0.0)
        adversary = ReinforceHPAdversary(prior, phi_opt, LearnableHPConfig(entropy_weight=0.0))
    else:
        adversary = ReweightAdversary(RegressionMockPrior(batch_size=4))
    cfg = SchemeConfig(
        init="scratch", reward_refresh_every=2, anchor_refresh_every=3, cross_fit=False
    )
    return TrainingScheme(
        model,
        adversary,
        reward,
        loss_fn,
        opt,
        cfg,
        anchor=L2SPAnchor(model, gamma=0.1),
        scheduler=sched,
    )


def _params(s: TrainingScheme) -> list[torch.Tensor]:
    return [p.detach().clone() for p in s.model.module.parameters()]


@pytest.mark.parametrize("reinforce", [False, True])
def test_resumed_run_matches_uninterrupted(tmp_path: Path, reinforce: bool):
    straight = _build(reinforce)
    g = torch.Generator().manual_seed(7)
    losses_a = [straight.step(g)["loss"] for _ in range(8)]

    first = _build(reinforce)
    g1 = torch.Generator().manual_seed(7)
    losses_b = [first.step(g1)["loss"] for _ in range(4)]
    path = tmp_path / "state.pt"
    save_training_state(path, first, g1)

    resumed = _build(reinforce)
    torch.manual_seed(123)  # scramble globals: resume must restore them
    g2 = torch.Generator().manual_seed(999)
    info = load_training_state(path, resumed, g2)
    assert info["step"] == 4
    losses_b += [resumed.step(g2)["loss"] for _ in range(4)]

    assert losses_a == losses_b
    for pa, pb in zip(_params(straight), _params(resumed), strict=True):
        assert torch.equal(pa, pb)
    assert straight.optimizer.param_groups[0]["lr"] == resumed.optimizer.param_groups[0]["lr"]
    if reinforce:
        assert torch.equal(
            straight.adversary.prior.phi["a_logits"], resumed.adversary.prior.phi["a_logits"]
        )


def test_save_refuses_mid_refresh_window(tmp_path: Path):
    s = _build()
    g = torch.Generator().manual_seed(0)
    s.step(g)  # 1 of 2 pre-scored batches consumed; the other is still queued
    assert not s.at_refresh_boundary
    with pytest.raises(RuntimeError, match="refresh boundary"):
        save_training_state(tmp_path / "state.pt", s, g)


def test_save_is_atomic_and_overwrites(tmp_path: Path):
    s = _build()
    g = torch.Generator().manual_seed(0)
    path = tmp_path / "state.pt"
    for _ in range(2):
        s.step(g)
        s.step(g)
        save_training_state(path, s, g)
    assert path.exists()
    assert [p.name for p in tmp_path.iterdir()] == ["state.pt"]
    assert load_training_state(path, _build(), torch.Generator())["step"] == 4


def test_load_restores_global_rngs(tmp_path: Path):
    import random

    import numpy as np

    s = _build()
    g = torch.Generator().manual_seed(0)
    path = tmp_path / "state.pt"
    save_training_state(path, s, g)
    expected = (torch.rand(3), np.random.rand(3), random.random())
    fresh = _build()
    torch.manual_seed(5), np.random.seed(5), random.seed(5)
    load_training_state(path, fresh, g)
    got = (torch.rand(3), np.random.rand(3), random.random())
    assert torch.equal(expected[0], got[0])
    assert np.array_equal(expected[1], got[1])
    assert expected[2] == got[2]
