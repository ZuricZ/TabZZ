import torch

from tabzz.config.base import ModelConfig, PriorConfig, LearnableHPConfig
from tabzz.adapters.tabicl_model import TabICLModel
from tabzz.priors.learnable_hp_prior import LearnableHPPrior
from tabzz.priors.tilted_prior import TiltedPrior
from tabzz.losses.signal_crps import SignalCRPS
from tabzz.priors.baselines import SignalRegretBaseline


def _build(seq_len=48, m=99):
    mcfg = ModelConfig.tiny()
    mcfg.task = "regression"
    mcfg.num_quantiles = m
    mcfg.decoupled_head = True
    model = TabICLModel(mcfg, device="cpu")
    prior = LearnableHPPrior(
        cfg=LearnableHPConfig(),
        prior_cfg=PriorConfig(
            task="regression", batch_size=4, max_seq_len=seq_len,
            min_features=4, max_features=6,
            privileged=True, privileged_mc_samples=4,
        ),
        device="cpu",
    )
    loss = SignalCRPS(num_quantiles=m)
    baseline = SignalRegretBaseline(loss)
    return model, prior, loss, baseline


def test_tilted_prior_accepts_signal_pair():
    # The requires_proper_loss guard must accept (SignalCRPS, SignalRegretBaseline).
    model, prior, loss, baseline = _build()
    tilted = TiltedPrior(prior, model, baseline, loss, beta=1.0)
    assert tilted.beta == 1.0


def test_signal_regret_is_graded_and_positive():
    # The payoff: an untrained model has POSITIVE, NON-UNIFORM signal regret on the
    # synthetic prior — unlike GBDT-regret, which was 0/uniform there.
    model, prior, loss, baseline = _build()
    tilted = TiltedPrior(prior, model, baseline, loss, beta=1.0)
    g = torch.Generator().manual_seed(0)
    wb = tilted.sample(4, generator=g)
    assert wb.excess.shape == (4,)
    assert torch.isfinite(wb.excess).all()
    assert (wb.excess >= 0).all()
    assert wb.excess.max() > 0.0            # signal regret has signal
    assert wb.excess.std() > 1e-4           # graded across datasets (not degenerate)
    assert torch.allclose(wb.weights.sum(), torch.tensor(1.0), atol=1e-5)
