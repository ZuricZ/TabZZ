import pytest
import torch

from tabzz.losses.registry import make_loss
from tabzz.priors.baselines import OracleBaseline, ProgressBaseline
from tabzz.priors.rewards import RawLossReward, RegretReward
from tabzz.priors.tilted_prior import TiltedPrior
from tests.helpers import RegressionMockPrior, tiny_regression_model


def _crps():
    return make_loss("crps", num_quantiles=999)


class _InvalidatingBaseline(OracleBaseline):
    """Oracle floor that marks dataset 0 unscorable (like a degenerate GBDT fit)."""

    def __call__(self, batch):
        out = super().__call__(batch)
        self.last_valid = torch.ones(out.shape[0], dtype=torch.bool)
        self.last_valid[0] = False
        return out


def test_regret_reward_zeroes_invalid_datasets():
    loss_fn = _crps()
    model = tiny_regression_model()
    b = RegressionMockPrior(batch_size=3).sample(3, generator=torch.Generator().manual_seed(0))
    out = RegretReward(loss_fn, _InvalidatingBaseline(loss_fn))(model, b)
    assert out.g.shape == (3,) and out.valid.tolist() == [False, True, True]
    assert out.g[0] == 0.0 and (out.g[1:] > 0).all()


class _ImproperLoss:
    """Stub scoring rule flagged not strictly proper (NLL is proper, so it can't be used)."""

    is_strictly_proper = False

    def __call__(self, prediction, batch):
        return torch.zeros(prediction.shape[0])


def test_regret_reward_requires_proper_loss():
    with pytest.raises(TypeError, match="strictly proper"):
        RegretReward(_ImproperLoss(), OracleBaseline(_crps()))


def test_regret_reward_observe_updates_progress_baseline():
    """F9: ProgressBaseline.update must be driven by the scheme via observe()."""
    base = ProgressBaseline()
    RegretReward(_crps(), base, clamp=True).observe(0.7)
    b = RegressionMockPrior().sample(2, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(base(b), torch.full((2,), 0.7))


def test_raw_loss_reward_objective_has_grad_to_data():
    """TabICL zero-inits attention out_proj/FFN branches (fixup-style cold start:
    every residual block is the identity at t=0), so RowInteraction's CLS
    cross-attention output is data-independent before the first optimizer step;
    the same reason the reparam pathwise gradient is only picked up after a
    theta step in TrainingScheme.step(). One warm-up step (any data) breaks
    that symmetry, matching how the schemes always warm up theta before any
    pathwise use.
    """
    model = tiny_regression_model()
    prior = RegressionMockPrior()
    opt = torch.optim.SGD(model.trainable_parameters(), lr=1e-2)
    warm = prior.sample(2, generator=torch.Generator().manual_seed(1))
    opt.zero_grad()
    RawLossReward(_crps()).objective(model, warm).sum().backward()
    opt.step()

    b = prior.sample(2, generator=torch.Generator().manual_seed(0))
    from dataclasses import replace

    X = b.X.clone().requires_grad_(True)
    obj = RawLossReward(_crps()).objective(model, replace(b, X=X))
    obj.sum().backward()
    assert X.grad is not None and X.grad.abs().sum() > 0
    assert RawLossReward(_crps()).differentiable
    assert not RegretReward(_crps(), OracleBaseline(_crps())).differentiable


def test_tilted_prior_cross_fit_ess_and_logprob_capture():
    loss_fn = _crps()
    model = tiny_regression_model()
    prior = RegressionMockPrior(batch_size=8)
    tp = TiltedPrior(
        prior,
        model,
        reward=RegretReward(loss_fn, OracleBaseline(loss_fn)),
        beta_mode="ess",
        ess_target_frac=0.5,
        cross_fit=True,
    )
    model.train()
    wb = tp.sample(8, generator=torch.Generator().manual_seed(0))
    assert model.module.training is True  # module flag restored after stop-grad scoring
    n = int(wb.batch.train_sizes.min())
    m = wb.batch.X.shape[1] - n
    assert wb.score_batch.X.shape[1] == n + m // 2
    assert wb.loss_batch.X.shape[1] == n + (m - m // 2)
    assert wb.log_prob is None  # mock prior has no log_prob
    from tabzz.priors.tilt import ess_fraction

    assert abs(ess_fraction(wb.weights) - 0.5) < 0.05 or wb.beta_saturated


def test_tilted_prior_legacy_constructor_still_works():
    loss_fn = _crps()
    tp = TiltedPrior(
        RegressionMockPrior(), tiny_regression_model(), OracleBaseline(loss_fn), loss_fn, beta=0.0
    )
    wb = tp.sample(2, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(wb.weights, torch.full((2,), 0.5))
    assert wb.loss_batch is wb.batch and wb.valid.all()
