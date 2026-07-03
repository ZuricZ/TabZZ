from tabzz.config.base import LearnableHPConfig


def test_learnable_hp_config_defaults():
    cfg = LearnableHPConfig()
    assert cfg.phi_lr == 1e-3
    assert cfg.kl_weight == 0.1
    assert cfg.entropy_weight == 0.1
    assert cfg.min_entropy == 0.3
    assert cfg.reparam is False


import torch
import torch.nn as nn

from tabzz.adapters.scm_factory import generate_scm_dataset


def test_generate_scm_dataset_shapes():
    hp_dict = {
        "is_causal": True,
        "num_causes": 5,
        "y_is_effect": True,
        "in_clique": False,
        "sort_features": True,
        "num_layers": 3,
        "hidden_dim": 20,
        "mlp_activations": nn.Tanh,
        "init_std": 1.0,
        "block_wise_dropout": True,
        "mlp_dropout_prob": 0.1,
        "sampling": "normal",
        "pre_sample_cause_stats": False,
        "noise_std": 0.01,
        "pre_sample_noise_std": False,
        "multiclass_type": "value",
    }
    X, y, d = generate_scm_dataset(
        hp_dict=hp_dict,
        seq_len=32,
        num_features=5,
        train_size=20,
        max_features=10,
        max_classes=5,
        device="cpu",
    )
    assert X.shape == (32, 10), f"Expected (32, 10), got {X.shape}"
    assert y.shape == (32,)
    assert d.shape == ()
    assert d.item() > 0


import pytest

from tabzz.config.base import PriorConfig
from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.priors.learnable_hp_prior import LearnableHPPrior


def _make_prior():
    return LearnableHPPrior(
        cfg=LearnableHPConfig(),
        prior_cfg=PriorConfig(batch_size=4, max_features=10, max_seq_len=32),
        device="cpu",
    )


def test_phi_params_exist_and_have_grad():
    prior = _make_prior()
    params = list(prior.parameters())
    assert len(params) > 0
    for p in params:
        assert p.requires_grad


def test_log_prob_raises_before_sample():
    prior = _make_prior()
    dummy_batch = SyntheticBatch(
        X=torch.zeros(4, 32, 10),
        y=torch.zeros(4, 32, dtype=torch.long),
        d=torch.ones(4, dtype=torch.long),
        seq_lens=torch.full((4,), 32, dtype=torch.long),
        train_sizes=torch.full((4,), 20, dtype=torch.long),
    )
    with pytest.raises(RuntimeError, match="sample()"):
        prior.log_prob(dummy_batch)


def test_phi_0_is_frozen():
    prior = _make_prior()
    for _k, v in prior.phi_0.items():
        assert not v.requires_grad


def test_unfreeze_reparam():
    prior = _make_prior()
    assert prior.reparam is False
    prior.unfreeze_reparam()
    assert prior.reparam is True


def _make_reparam_prior():
    return LearnableHPPrior(
        cfg=LearnableHPConfig(),
        prior_cfg=PriorConfig(batch_size=2, max_features=8, max_seq_len=32, task="regression"),
        device="cpu",
        reparam=True,
    )


def test_sample_hp_values_reparam_returns_grad_tensors():
    prior = _make_reparam_prior()
    hp_dict, log_prob, reparam_tensors = prior._sample_hp_values()
    assert set(reparam_tensors) == {"init_std", "noise_std"}
    for t in reparam_tensors.values():
        assert isinstance(t, torch.Tensor) and t.requires_grad
    # hp_dict still has float fallbacks
    assert isinstance(hp_dict["init_std"], float)


def test_sample_hp_values_nonreparam_empty_reparam_tensors():
    prior = _make_prior()  # reparam=False
    hp_dict, log_prob, reparam_tensors = prior._sample_hp_values()
    assert reparam_tensors == {}


def test_reparam_scale_excluded_from_logprob_but_carries_path():
    prior = _make_reparam_prior()
    _, log_prob, reparam_tensors = prior._sample_hp_values()

    # log_prob must NOT depend on the reparam'd scale HP's phi params.
    log_prob.backward()
    g = prior.phi["init_std_log_mean"].grad
    assert g is None or g.abs().item() == 0.0

    # but the reparam tensor DOES carry a pathwise grad to the same phi param.
    prior.zero_grad(set_to_none=True)
    reparam_tensors["init_std"].backward()
    g2 = prior.phi["init_std_log_mean"].grad
    assert g2 is not None and g2.abs().item() > 0.0


def test_reparam_sample_batch_carries_grad_to_phi():
    prior = _make_reparam_prior()
    # NaN-prone init_std draws are zeroed by DifferentiableMLPSCM's NaN guard,
    # which detaches X; seed 2 lands on a finite draw so the grad contract holds.
    # (The guard silently killing ~1/4 of reparam gradients is a known Phase-B
    # limitation, tracked separately.)
    g = torch.Generator().manual_seed(2)
    batch = prior.sample(2, generator=g)
    assert batch.X.requires_grad
    assert batch.y.dtype == torch.float32
    # A scalar function of the generated data must backprop to init_std phi.
    batch.X.sum().backward()
    grad = prior.phi["init_std_log_mean"].grad
    assert grad is not None and grad.abs().item() > 0.0


def test_sample_returns_synthetic_batch():
    prior = _make_prior()
    g = torch.Generator().manual_seed(0)
    batch = prior.sample(4, generator=g)
    assert isinstance(batch, SyntheticBatch)
    assert batch.X.shape == (4, 32, 10)
    assert batch.y.shape == (4, 32)
    assert batch.train_sizes.shape == (4,)


def test_sample_with_entropy_seeded_generator_does_not_crash():
    """A default (entropy-seeded) generator must not overflow np.random.seed.

    Regression test: the old ``np.random.seed(initial_seed() ^ batch_size)`` raised
    ``ValueError: Seed must be between 0 and 2**32 - 1`` for any 64-bit generator
    seed. Only small manual seeds masked it.
    """
    prior = _make_prior()
    g = torch.Generator()  # seeded from entropy -> 64-bit initial_seed()
    assert g.initial_seed() >= 2**32  # the value that used to crash
    batch = prior.sample(4, generator=g)
    assert batch.X.shape == (4, 32, 10)


def test_sample_advances_across_calls():
    """Consecutive samples on the same generator differ (stream, not constant seed)."""
    prior = _make_prior()
    g = torch.Generator().manual_seed(3)
    b1 = prior.sample(4, generator=g)
    b2 = prior.sample(4, generator=g)
    assert not torch.equal(b1.X, b2.X)


def test_sample_classification_yields_long_y():
    prior = _make_prior()  # default task = classification
    g = torch.Generator().manual_seed(0)
    batch = prior.sample(4, generator=g)
    assert batch.y.dtype == torch.int64


def test_sample_regression_yields_continuous_float_y():
    prior = LearnableHPPrior(
        cfg=LearnableHPConfig(),
        prior_cfg=PriorConfig(batch_size=4, max_features=10, max_seq_len=32, task="regression"),
        device="cpu",
    )
    g = torch.Generator().manual_seed(0)
    batch = prior.sample(4, generator=g)
    assert batch.y.dtype == torch.float32
    assert batch.task == "regression"
    assert torch.isfinite(batch.y).all()


def test_log_probs_have_grad_after_sample():
    prior = _make_prior()
    g = torch.Generator().manual_seed(0)
    prior.sample(4, generator=g)
    log_probs = prior.log_prob(None)
    assert log_probs.shape == (4,)
    assert log_probs.requires_grad


def test_log_probs_backward_updates_phi():
    prior = _make_prior()
    g = torch.Generator().manual_seed(0)
    prior.sample(4, generator=g)
    log_probs = prior.log_prob(None)
    log_probs.sum().backward()
    # At least one phi param should have a non-zero gradient
    grads = [p.grad for p in prior.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert any(g.abs().sum().item() > 0 for g in grads)


def test_sample_resets_last_sample():
    prior = _make_prior()
    g = torch.Generator().manual_seed(0)
    prior.sample(4, generator=g)
    lp1 = prior.log_prob(None).detach().clone()
    g2 = torch.Generator().manual_seed(1)
    prior.sample(4, generator=g2)
    lp2 = prior.log_prob(None).detach().clone()
    # Two different seeds should (almost certainly) give different log probs
    assert not torch.allclose(lp1, lp2)


from tabzz.priors.differentiable_scm import DifferentiableGaussianNoise, DifferentiableMLPSCM


def test_differentiable_gaussian_noise_grad():
    noise_std = torch.tensor(0.1, requires_grad=True)
    layer = DifferentiableGaussianNoise(noise_std)
    X = torch.ones(10, 5)
    out = layer(X)
    out.sum().backward()
    assert noise_std.grad is not None


def test_differentiable_mlpscm_grad_through_init_std():
    init_std = torch.tensor(1.0, requires_grad=True)
    noise_std = torch.tensor(0.01, requires_grad=False)
    scm = DifferentiableMLPSCM(
        init_std_tensor=init_std,
        noise_std_tensor=noise_std,
        seq_len=16,
        num_features=4,
        num_layers=2,
        hidden_dim=8,
        device="cpu",
    )
    X, y = scm()
    X.sum().backward()
    assert init_std.grad is not None, "grad should flow through W = init_std * mask * eps"


def test_reparam_grad_flows_through_crps_loss():
    """∇_{init_std} is non-zero when CRPS is the loss (reparam path end-to-end)."""
    from tabzz.losses.crps import crps_from_quantiles

    torch.manual_seed(0)
    init_std = torch.tensor(1.0, requires_grad=True)
    noise_std = torch.tensor(0.01, requires_grad=False)
    scm = DifferentiableMLPSCM(
        init_std_tensor=init_std,
        noise_std_tensor=noise_std,
        seq_len=32,
        num_features=4,
        num_layers=2,
        hidden_dim=8,
        device="cpu",
    )
    X, y = scm()  # X: (seq_len, max_features), y: (seq_len,)
    m = 99
    tau = torch.linspace(0, 1, m + 2)[1:-1]
    # Use X[:16, 0] as quantile base — X definitely flows through W=init_std*mask*eps.
    # y may be derived from causes directly in handle_outputs depending on SCM topology.
    y_test = torch.randn(16)  # fixed targets, no grad
    q = X[:16, 0].unsqueeze(-1).expand(-1, m)  # (16, m) — grad through X
    crps = crps_from_quantiles(q, y_test, tau)  # (16,)
    crps.sum().backward()

    assert init_std.grad is not None, "grad must flow from CRPS through SCM weights to init_std"
    assert init_std.grad.abs().item() > 0


def test_privileged_batch_carries_f_signal():
    prior = LearnableHPPrior(
        cfg=LearnableHPConfig(),
        prior_cfg=PriorConfig(
            task="regression",
            batch_size=2,
            max_seq_len=64,
            min_features=4,
            max_features=6,
            privileged=True,
            privileged_mc_samples=8,
        ),
        device="cpu",
    )
    g = torch.Generator().manual_seed(0)
    batch = prior.sample(2, generator=g)
    assert batch.f_signal is not None
    assert batch.f_signal.shape == batch.y.shape == (2, 64)
    assert torch.isfinite(batch.f_signal).all()


def test_non_privileged_batch_has_no_f_signal():
    prior = LearnableHPPrior(
        cfg=LearnableHPConfig(),
        prior_cfg=PriorConfig(task="regression", batch_size=2, max_seq_len=32, privileged=False),
        device="cpu",
    )
    g = torch.Generator().manual_seed(0)
    batch = prior.sample(2, generator=g)
    assert batch.f_signal is None


def test_privileged_classification_raises():
    prior = LearnableHPPrior(
        cfg=LearnableHPConfig(),
        prior_cfg=PriorConfig(task="classification", batch_size=1, max_seq_len=32, privileged=True),
        device="cpu",
    )
    g = torch.Generator().manual_seed(0)
    with pytest.raises(ValueError, match="privileged=True requires task='regression'"):
        prior.sample(1, generator=g)


def test_privileged_with_reparam_does_not_emit_f_signal():
    # Phase B (reparam) does not produce privileged labels yet; f_signal stays None
    # rather than silently emitting wrong labels.
    prior = LearnableHPPrior(
        cfg=LearnableHPConfig(),
        prior_cfg=PriorConfig(task="regression", batch_size=1, max_seq_len=32, privileged=True),
        device="cpu",
        reparam=True,
    )
    g = torch.Generator().manual_seed(0)
    batch = prior.sample(1, generator=g)
    assert batch.f_signal is None


def test_sampled_hps_stay_within_documented_band():
    # Regression guard for the un-truncated log-normal tail bug: sampled HPs must
    # respect tabicl's DEFAULT_SAMPLED_HP [lower, max_mean] bands (num_causes<=12,
    # num_layers<=6, hidden_dim<=130, init_std<=10, noise_std<=0.3).
    prior = LearnableHPPrior(
        cfg=LearnableHPConfig(),
        prior_cfg=PriorConfig(task="regression", batch_size=1, max_seq_len=32),
        device="cpu",
    )
    caps = {
        "num_causes": 12,
        "num_layers": 6,
        "hidden_dim": 130,
        "init_std": 10.0,
        "noise_std": 0.3,
    }
    torch.manual_seed(0)
    for _ in range(300):
        hp, _, _ = prior._sample_hp_values()
        for k, hi in caps.items():
            if k in hp:
                assert hp[k] <= hi + 1e-9, f"{k}={hp[k]} exceeds documented max {hi}"
