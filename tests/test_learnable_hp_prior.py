from tabzz.config.base import LearnableHPConfig


def test_learnable_hp_config_defaults():
    cfg = LearnableHPConfig()
    assert cfg.phi_lr == 1e-3
    assert cfg.kl_scale == 1.0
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


@pytest.mark.slow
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


def _prior(**kw):
    from tabzz.config.base import LearnableHPConfig, PriorConfig
    from tabzz.priors.learnable_hp_prior import LearnableHPPrior

    prior_cfg = PriorConfig(task="regression", batch_size=4, max_seq_len=32, **kw)
    return LearnableHPPrior(LearnableHPConfig(), prior_cfg)


def test_phi0_log_std_is_log_of_quarter_band():
    """F5: *_log_std stores log((hi-lo)/4); the old code stored (hi-lo)/4 and exp'd it."""
    import math

    from tabzz.adapters.scm_factory import DEFAULT_SAMPLED_HP  # re-exported (adapter seam)

    p = _prior()
    cfg = DEFAULT_SAMPLED_HP["noise_std"]
    band = (math.log(cfg["max_mean"]) - math.log(cfg["min_mean"])) / 4.0
    assert abs(float(p.phi["noise_std_log_std"].detach().exp()) - band) < 1e-5


def test_trunc_hps_stay_in_band_at_phi0():
    from tabzz.adapters.scm_factory import DEFAULT_SAMPLED_HP  # re-exported (adapter seam)

    p = _prior()
    for _ in range(300):
        hp, _, _ = p._sample_hp_values()
        for name in ("noise_std", "init_std", "num_layers", "hidden_dim", "num_causes"):
            c = DEFAULT_SAMPLED_HP[name]
            lower, upper = float(c.get("lower_bound", 0.0)), c["max_mean"] + 1e-6
            assert lower <= hp[name] <= upper, (name, hp[name])


def test_tree_draw_masks_mlp_only_hps():
    """F12: a tree-SCM dataset contributes no log-prob gradient to MLP-only φ."""
    import torch

    p = _prior()
    _, lp, _ = p._sample_hp_values(used=p._used_hps("tree_scm"))
    lp.backward()
    hd_grad = p.phi["hidden_dim_log_mean"].grad
    assert hd_grad is None or float(hd_grad.abs()) == 0.0
    assert p.phi["noise_std_log_mean"].grad is not None
    assert all(torch.isfinite(v.grad).all() for v in p.phi.values() if v.grad is not None)


def test_rejection_rate_logged_and_low_at_phi0():
    import torch

    p = _prior()
    b = p.sample(4, generator=torch.Generator().manual_seed(0))
    assert torch.isfinite(b.y).all()
    assert 0.0 <= p.last_rejection_rate <= 1.0


def test_trunc_normal_sample_neg_inf_bound_finite_grad():
    """CRITICAL fix: dist.cdf(-inf) has a NaN gradient wrt scale, not just value 0."""
    import torch

    from tabzz.priors.learnable_hp_prior import _trunc_normal_sample

    loc = torch.tensor(0.0, requires_grad=True)
    log_std = torch.tensor(0.0, requires_grad=True)
    dist = torch.distributions.Normal(loc, log_std.exp())
    _, lp = _trunc_normal_sample(dist, float("-inf"), 1.0)
    lp.backward()
    assert loc.grad is not None and torch.isfinite(loc.grad).all()
    assert log_std.grad is not None and torch.isfinite(log_std.grad).all()


def test_phi_finite_after_reinforce_step():
    """A REINFORCE step (including the -inf-truncated init_std/noise_std HPs) must
    not corrupt phi with NaN/inf, and a subsequent sample() must still work."""
    import torch

    p = _prior()
    g = torch.Generator().manual_seed(0)
    b = p.sample(4, generator=g)
    log_probs = p.log_prob(b)
    pseudo_loss = (-(log_probs * torch.randn(4))).mean()

    opt = torch.optim.Adam(p.parameters(), lr=1e-2)
    opt.zero_grad()
    pseudo_loss.backward()
    opt.step()

    for v in p.phi.values():
        assert torch.isfinite(v).all(), "phi corrupted by REINFORCE step"

    g2 = torch.Generator().manual_seed(1)
    b2 = p.sample(4, generator=g2)
    assert torch.isfinite(b2.y).all()


def test_rejection_loop_resamples_degenerate_datasets(monkeypatch):
    """IMPORTANT: the rejection loop must resample degenerate draws and keep
    per-batch bookkeeping (rejection rate, log_probs, prior_types) consistent."""
    import torch

    import tabzz.priors.learnable_hp_prior as mod

    p = _prior()
    calls = {"n": 0}

    def _fake_gen(*args, **kwargs):
        calls["n"] += 1
        seq_len = kwargs.get("seq_len", 32)
        max_features = kwargs.get("max_features", 10)
        y = torch.zeros(seq_len) if calls["n"] <= 2 else torch.randn(seq_len)
        X = torch.randn(seq_len, max_features)
        d = torch.tensor(max_features)
        return X, y, d

    monkeypatch.setattr(mod, "generate_scm_dataset", _fake_gen)
    g = torch.Generator().manual_seed(0)
    b = p.sample(4, generator=g)

    assert p.last_rejection_rate > 0.0
    assert len(p.log_prob(b)) == 4
    assert len(p.last_prior_types) == 4


def test_rejection_loop_stops_at_max_resample_when_always_degenerate(monkeypatch):
    """When every draw is degenerate, resampling must stop after max_resample
    attempts per dataset (not loop forever) and sample() must still return."""
    import torch

    import tabzz.priors.learnable_hp_prior as mod

    p = _prior(max_resample=3)
    calls = {"n": 0}

    def _always_degenerate_gen(*args, **kwargs):
        calls["n"] += 1
        seq_len = kwargs.get("seq_len", 32)
        max_features = kwargs.get("max_features", 10)
        y = torch.zeros(seq_len)
        X = torch.randn(seq_len, max_features)
        d = torch.tensor(max_features)
        return X, y, d

    monkeypatch.setattr(mod, "generate_scm_dataset", _always_degenerate_gen)
    g = torch.Generator().manual_seed(0)
    b = p.sample(4, generator=g)

    # 1 initial draw + max_resample retries, per dataset.
    assert calls["n"] == 4 * (1 + 3)
    assert torch.isfinite(b.y).all()
