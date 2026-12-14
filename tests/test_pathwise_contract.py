import pytest
import torch
import torch.nn as nn

from tabzz.config.base import SchemeConfig
from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.interfaces.prior import Prior
from tabzz.losses.registry import make_loss
from tabzz.priors.baselines import OracleBaseline
from tabzz.priors.rewards import RawLossReward, RegretReward
from tabzz.training.scheme.adversaries import Adversary
from tabzz.training.scheme.unified import TrainingScheme
from tests.helpers import tiny_regression_model


class ToyLinearSCMPrior(nn.Module, Prior):
    """y = X·w + noise with learnable w, a trainable generator (APT-style)."""

    def __init__(self, H=4, T=32, batch_size=2):
        nn.Module.__init__(self)
        self.w = nn.Parameter(torch.full((H,), 0.5))
        self.w0 = self.w.detach().clone()
        self.H, self.T, self.batch_size = H, T, batch_size

    def sample(self, batch_size, *, generator):
        X = torch.randn(batch_size, self.T, self.H, generator=generator)
        y = X @ self.w + 0.1 * torch.randn(batch_size, self.T, generator=generator)
        B, T = batch_size, self.T
        return SyntheticBatch(
            X=X,
            y=y,
            d=torch.full((B,), self.H),
            seq_lens=torch.full((B,), T),
            train_sizes=torch.full((B,), T // 2),
            task="regression",
        )


class ToyPathwiseAdversary(Adversary):
    mode = "pathwise"
    within_batch_tilt = False

    def __init__(self, prior):
        super().__init__(prior)
        self.opt = torch.optim.SGD(prior.parameters(), lr=0.1)
        self.record = {}

    def step(self, ctx):
        w_grad = self.prior.w.grad
        self.record["w_grad_before"] = None if w_grad is None else w_grad.clone()
        self.record["theta_frozen"] = all(not p.requires_grad for p in ctx_theta(ctx))
        self.opt.zero_grad()
        obj = ctx.reward.objective(ctx.model, ctx.weighted[0].batch).mean()
        (-obj).backward()
        self.record["w_grad"] = self.prior.w.grad.detach().clone()
        self.opt.step()
        return {"adv_obj": float(obj.detach())}

    def reset(self):
        with torch.no_grad():
            self.prior.w.copy_(self.prior.w0)


_THETA = {}


def ctx_theta(ctx):
    return _THETA["params"]


def _scheme(reward_kind="raw", reset_every=0):
    torch.manual_seed(0)
    model = tiny_regression_model()
    loss_fn = make_loss("crps", num_quantiles=999)
    if reward_kind == "raw":
        reward = RawLossReward(loss_fn)
    else:
        reward = RegretReward(loss_fn, OracleBaseline(loss_fn))
    adv = ToyPathwiseAdversary(ToyLinearSCMPrior())
    opt = torch.optim.SGD(model.trainable_parameters(), lr=1e-3)
    cfg = SchemeConfig(init="scratch", cross_fit=False, adversary_reset_every=reset_every)
    s = TrainingScheme(model, adv, reward, loss_fn, opt, cfg)
    _THETA["params"] = s._theta_params
    return s, adv


def test_generator_gets_ascent_gradient():
    s, adv = _scheme()
    s.step(torch.Generator().manual_seed(0))
    g = adv.record["w_grad"]
    assert torch.isfinite(g).all() and g.abs().sum() > 0


def test_no_gradient_crosses_between_players():
    s, adv = _scheme()
    s.step(torch.Generator().manual_seed(0))
    assert adv.record["w_grad_before"] is None  # θ step used a detached batch
    assert adv.record["theta_frozen"] is True  # adversary ran with θ frozen
    assert all(p.requires_grad for p in s._theta_params)  # restored afterwards


def test_reset_restores_initial_weights():
    s, adv = _scheme(reset_every=1)
    s.step(torch.Generator().manual_seed(0))
    assert torch.equal(adv.prior.w.detach(), adv.prior.w0)


def test_pathwise_with_gbdt_style_regret_rejected():
    with pytest.raises(ValueError, match="not differentiable"):
        _scheme(reward_kind="regret")


def test_reshape_hp_reparam_pathwise_reaches_init_std_phi():
    """The real pathwise path: LearnableHPPrior(reparam) + RawLossReward through the loop."""
    from tabzz.config.base import LearnableHPConfig, PriorConfig, SchemeConfig
    from tabzz.priors.learnable_hp_prior import LearnableHPPrior
    from tabzz.training.scheme import build_scheme

    torch.manual_seed(0)
    prior = LearnableHPPrior(
        LearnableHPConfig(entropy_weight=0.0, kl_scale=0.0),
        PriorConfig(task="regression", batch_size=2, max_seq_len=32, max_features=5),
        reparam=True,
    )
    s = build_scheme(
        SchemeConfig(init="scratch", adversary="reshape_hp", cross_fit=False),
        model=tiny_regression_model(),
        prior=prior,
        loss_fn=make_loss("crps", num_quantiles=999),
        baseline=None,
        lr=1e-3,
        learnable_hp_cfg=LearnableHPConfig(entropy_weight=0.0, kl_scale=0.0),
    )
    assert s.adversary.mode == "pathwise"
    before = prior.phi["init_std_log_mean"].detach().clone()
    s.step(torch.Generator().manual_seed(0))
    assert not torch.equal(prior.phi["init_std_log_mean"].detach(), before)
