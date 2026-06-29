import torch

from tabzz.adapters.tabicl_model import TabICLModel
from tabzz.config.base import LearnableHPConfig, ModelConfig, PriorConfig
from tabzz.losses.signal_crps import SignalCRPS
from tabzz.priors.baselines import SignalRegretBaseline
from tabzz.priors.learnable_hp_prior import LearnableHPPrior
from tabzz.priors.tilted_prior import TiltedPrior


def _build(seq_len=48, m=99):
    mcfg = ModelConfig.tiny()
    mcfg.task = "regression"
    mcfg.num_quantiles = m
    mcfg.decoupled_head = True
    model = TabICLModel(mcfg, device="cpu")
    prior = LearnableHPPrior(
        cfg=LearnableHPConfig(),
        prior_cfg=PriorConfig(
            task="regression",
            batch_size=4,
            max_seq_len=seq_len,
            min_features=4,
            max_features=6,
            privileged=True,
            privileged_mc_samples=4,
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
    assert wb.excess.max() > 0.0  # signal regret has signal
    assert wb.excess.std() > 1e-4  # graded across datasets (not degenerate)
    assert torch.allclose(wb.weights.sum(), torch.tensor(1.0), atol=1e-5)


def test_alternating_scheme_signal_regret_step_runs():
    from tabzz.config.base import TiltConfig
    from tabzz.losses.decoupled import DecoupledLoss
    from tabzz.training.scheme import AlternatingScheme

    model, prior, sig_loss, baseline = _build(seq_len=48, m=99)
    tilted = TiltedPrior(prior, model, baseline, sig_loss, beta=1.0)
    theta_opt = torch.optim.AdamW(model.trainable_parameters(), lr=1e-3)
    phi_opt = torch.optim.SGD(prior.parameters(), lr=1e-2)
    tilt_cfg = TiltConfig(
        beta=1.0,
        beta_mode="ess",
        ess_target_frac=0.5,
        stop_grad=True,
        reference_refresh_every=1,
        phi_steps_per_theta_step=1,
    )
    # theta-step trains the FULL decoupled loss; the tilt (inside `tilted`) uses signal regret.
    train_loss = DecoupledLoss(num_quantiles=99, num_conv_samples=8)
    scheme = AlternatingScheme(
        model,
        tilted,
        train_loss,
        theta_opt,
        tilt_cfg,
        grad_clip=1.0,
        phi_optimizer=phi_opt,
        guard_cfg=LearnableHPConfig(),
    )
    g = torch.Generator().manual_seed(0)
    metrics = None
    for _ in range(2):
        metrics = scheme.step(g)
    assert torch.isfinite(torch.tensor(metrics["loss"]))
    assert metrics["mean_excess"] > 0.0  # signal regret is live
    assert 0.0 < metrics["ess_frac"] <= 1.0
    assert metrics["beta"] >= 0.0
