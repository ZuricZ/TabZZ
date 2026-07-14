import pytest
import torch

from tabzz.adapters.tabicl_model import TabICLModel
from tabzz.adapters.tabicl_prior import TabICLPrior
from tabzz.config.base import ModelConfig, PriorConfig, TiltConfig
from tabzz.losses.nll import NLLLoss
from tabzz.priors.baselines import SurrogateBaseline
from tabzz.priors.tilted_prior import TiltedPrior
from tabzz.training.scheme import AlternatingScheme
from tabzz.utils.seed import set_seed


@pytest.fixture
def scheme_components():
    set_seed(0)
    device = "cpu"
    model = TabICLModel(ModelConfig.tiny(), device=device)
    base_prior = TabICLPrior(
        PriorConfig(batch_size=4, max_features=8, max_seq_len=64), device=device
    )
    baseline = SurrogateBaseline(n_neighbors=2)
    loss_fn = NLLLoss()
    tilted = TiltedPrior(base_prior, model, baseline, loss_fn, beta=1.0)
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=1e-3)
    tilt_cfg = TiltConfig(beta=1.0, baseline="surrogate")
    return AlternatingScheme(model, tilted, loss_fn, optimizer, tilt_cfg)


def test_scheme_step_returns_metrics(scheme_components):
    scheme = scheme_components
    g = torch.Generator()
    g.manual_seed(0)
    metrics = scheme.step(generator=g)
    assert "loss" in metrics
    assert "mean_excess" in metrics
    assert isinstance(metrics["loss"], float)
    assert isinstance(metrics["mean_excess"], float)


def test_scheme_loss_positive(scheme_components):
    scheme = scheme_components
    g = torch.Generator()
    g.manual_seed(1)
    metrics = scheme.step(generator=g)
    assert metrics["loss"] > 0


def test_scheme_runs_multiple_steps(scheme_components):
    scheme = scheme_components
    g = torch.Generator()
    g.manual_seed(2)
    for _ in range(5):
        metrics = scheme.step(generator=g)
    assert metrics["loss"] > 0


@pytest.mark.slow
def test_scheme_mean_excess_nonnegative(scheme_components):
    scheme = scheme_components
    g = torch.Generator()
    g.manual_seed(3)
    metrics = scheme.step(generator=g)
    assert metrics["mean_excess"] >= 0


# ---------------------------------------------------------------------------
# Learnable HP Prior integration tests
# ---------------------------------------------------------------------------

from tabzz.config.base import LearnableHPConfig
from tabzz.priors.baselines import ProgressBaseline
from tabzz.priors.learnable_hp_prior import LearnableHPPrior


def _make_learnable_scheme():
    model = TabICLModel(ModelConfig.tiny(), device="cpu")
    prior = LearnableHPPrior(
        cfg=LearnableHPConfig(),
        prior_cfg=PriorConfig(batch_size=2, max_features=5, max_seq_len=16),
        device="cpu",
    )
    baseline = ProgressBaseline()
    loss_fn = NLLLoss()
    tilted = TiltedPrior(base=prior, model=model, baseline=baseline, loss_fn=loss_fn, beta=1.0)
    theta_opt = torch.optim.SGD(model.trainable_parameters(), lr=1e-4)
    phi_opt = torch.optim.SGD(prior.parameters(), lr=1e-3)
    scheme = AlternatingScheme(
        model=model,
        tilted_prior=tilted,
        loss_fn=loss_fn,
        optimizer=theta_opt,
        tilt_cfg=TiltConfig(phi_steps_per_theta_step=1),
        phi_optimizer=phi_opt,
        guard_cfg=LearnableHPConfig(),
    )
    return scheme, prior


def test_scheme_step_returns_phi_monitoring_keys():
    scheme, _ = _make_learnable_scheme()
    g = torch.Generator().manual_seed(0)
    metrics = scheme.step(g)
    assert "kl_phi" in metrics
    assert "mean_phi_entropy" in metrics


def test_phi_params_updated_after_step():
    scheme, prior = _make_learnable_scheme()
    phi_before = {k: v.detach().clone() for k, v in prior.phi.items()}
    g = torch.Generator().manual_seed(0)
    scheme.step(g)
    changed = any(not torch.allclose(phi_before[k], prior.phi[k].detach()) for k in prior.phi)
    assert changed, "phi params should change after a step with phi_optimizer"


def test_scheme_backward_compat_no_phi_optimizer():
    """AlternatingScheme without phi_optimizer still works (existing tests)."""
    model = TabICLModel(ModelConfig.tiny(), device="cpu")
    prior = LearnableHPPrior(
        cfg=LearnableHPConfig(),
        prior_cfg=PriorConfig(batch_size=2, max_features=5, max_seq_len=16),
        device="cpu",
    )
    tilted = TiltedPrior(
        base=prior,
        model=model,
        baseline=ProgressBaseline(),
        loss_fn=NLLLoss(),
        beta=1.0,
    )
    scheme = AlternatingScheme(
        model=model,
        tilted_prior=tilted,
        loss_fn=NLLLoss(),
        optimizer=torch.optim.SGD(model.trainable_parameters(), lr=1e-4),
        tilt_cfg=TiltConfig(),
    )
    g = torch.Generator().manual_seed(0)
    metrics = scheme.step(g)
    assert "loss" in metrics  # base keys still present


# P2 — pluggable loss


class _RegressionMockPrior:
    """Minimal regression Prior that yields SyntheticBatch with float y values.

    Used to verify CRPS + monotone head runs end-to-end without requiring a
    full regression PriorDataset integration (out of scope for Phase 1).
    """

    def __init__(
        self,
        batch_size: int = 2,
        max_features: int = 5,
        seq_len: int = 32,
        train_frac: float = 0.5,
    ) -> None:
        self.batch_size = batch_size
        self.max_features = max_features
        self.seq_len = seq_len
        self.train_frac = train_frac

    def sample(self, batch_size: int, *, generator: torch.Generator):
        from tabzz.interfaces.dataset import SyntheticBatch

        B = batch_size
        T = self.seq_len
        H = self.max_features
        N = int(T * self.train_frac)

        X = torch.rand(B, T, H, generator=generator)
        # Continuous regression targets in [0, 1]
        y = torch.rand(B, T, generator=generator)
        d = torch.full((B,), H, dtype=torch.long)
        seq_lens = torch.full((B,), T, dtype=torch.long)
        train_sizes = torch.full((B,), N, dtype=torch.long)
        return SyntheticBatch(
            X=X,
            y=y,
            d=d,
            seq_lens=seq_lens,
            train_sizes=train_sizes,
            task="regression",
        )

    def log_prob(self, batch):
        raise NotImplementedError


def test_scheme_crps_regression_smoke():
    """AlternatingScheme runs one step under CRPS + monotone head (regression mode)."""
    from tabzz.adapters.tabicl_model import TabICLModel
    from tabzz.config.base import ModelConfig, TiltConfig
    from tabzz.losses.registry import make_loss
    from tabzz.priors.tilted_prior import TiltedPrior
    from tabzz.training.scheme import AlternatingScheme
    from tabzz.utils.seed import set_seed

    set_seed(0)
    DEVICE = "cpu"

    cfg = ModelConfig.tiny()
    cfg.task = "regression"

    model = TabICLModel(cfg, device=DEVICE)
    base_prior = _RegressionMockPrior(batch_size=2, max_features=5, seq_len=32)
    loss_fn = make_loss("crps", num_quantiles=cfg.num_quantiles)
    baseline = ProgressBaseline()
    tilted = TiltedPrior(base_prior, model, baseline, loss_fn, beta=1.0)
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=1e-3)
    tilt_cfg = TiltConfig(beta=1.0, baseline="progress")
    scheme = AlternatingScheme(model, tilted, loss_fn, optimizer, tilt_cfg)

    g = torch.Generator()
    g.manual_seed(0)
    metrics = scheme.step(generator=g)

    assert "loss" in metrics
    assert torch.isfinite(torch.tensor(metrics["loss"]))
    assert metrics["loss"] >= 0


def test_scheme_reparam_pathwise_reaches_init_std_phi():
    """Phase B: the pathwise term delivers a gradient to init_std_log_mean.

    init_std/noise_std are excluded from log_prob (REINFORCE) and guards are off,
    so the only gradient that can reach init_std_log_mean is the pathwise one
    through the grad-carrying batch. A hook captures that gradient during the
    inner backward (the optimizer zeroes it before step() returns). The magnitude
    is small — feature standardization divides out most of init_std's scale
    effect — but a non-zero grad proves the reparam path is wired end to end.
    """
    from tabzz.losses.registry import make_loss

    set_seed(0)
    cfg = ModelConfig.tiny()
    cfg.task = "regression"
    model = TabICLModel(cfg, device="cpu")
    prior = LearnableHPPrior(
        cfg=LearnableHPConfig(),
        prior_cfg=PriorConfig(batch_size=2, max_features=5, max_seq_len=16, task="regression"),
        device="cpu",
        reparam=True,
    )
    loss_fn = make_loss("crps", num_quantiles=cfg.num_quantiles)
    tilted = TiltedPrior(prior, model, ProgressBaseline(), loss_fn, beta=1.0)
    theta_opt = torch.optim.AdamW(model.trainable_parameters(), lr=1e-3)
    phi_opt = torch.optim.SGD(prior.parameters(), lr=1e-2)
    scheme = AlternatingScheme(
        model=model,
        tilted_prior=tilted,
        loss_fn=loss_fn,
        optimizer=theta_opt,
        tilt_cfg=TiltConfig(beta=1.0, baseline="progress", phi_steps_per_theta_step=1),
        phi_optimizer=phi_opt,
        guard_cfg=None,  # isolate the pathwise contribution
    )

    captured = []
    prior.phi["init_std_log_mean"].register_hook(lambda gr: captured.append(gr.detach().clone()))

    g = torch.Generator().manual_seed(0)
    metrics = scheme.step(g)

    assert torch.isfinite(torch.tensor(metrics["loss"]))
    assert captured, "no gradient reached init_std_log_mean"
    assert captured[-1].abs().item() > 0.0, "pathwise gradient to init_std is zero"


def test_scheme_reference_refresh_amortizes_sampling():
    """reference_refresh_every=N recomputes the (expensive) reference once per N
    steps; theta still updates every step."""
    model = TabICLModel(ModelConfig.tiny(), device="cpu")
    prior = LearnableHPPrior(
        cfg=LearnableHPConfig(),
        prior_cfg=PriorConfig(batch_size=2, max_features=5, max_seq_len=16),
        device="cpu",
    )
    tilted = TiltedPrior(prior, model, ProgressBaseline(), NLLLoss(), beta=1.0)
    scheme = AlternatingScheme(
        model=model,
        tilted_prior=tilted,
        loss_fn=NLLLoss(),
        optimizer=torch.optim.SGD(model.trainable_parameters(), lr=1e-4),
        tilt_cfg=TiltConfig(phi_steps_per_theta_step=1, reference_refresh_every=3),
        phi_optimizer=torch.optim.SGD(prior.parameters(), lr=1e-3),
    )
    base = scheme.tilted_prior.base
    calls = {"n": 0}
    orig = base.sample

    def counting(*a, **k):
        calls["n"] += 1
        return orig(*a, **k)

    base.sample = counting
    g = torch.Generator().manual_seed(0)
    for _ in range(3):
        m = scheme.step(g)
        assert torch.isfinite(torch.tensor(m["loss"]))  # theta steps every step
    assert calls["n"] == 1, f"expected 1 sample over 3 steps, got {calls['n']}"


def test_scheme_nll_via_registry_matches_direct():
    """make_loss('nll') in AlternatingScheme reproduces the same loss as NLLLoss()."""
    from tabzz.losses.registry import make_loss

    def _make_scheme(loss_fn):
        set_seed(99)
        model = TabICLModel(ModelConfig.tiny(), device="cpu")
        prior = TabICLPrior(PriorConfig(batch_size=4, max_features=8, max_seq_len=64), device="cpu")
        baseline = SurrogateBaseline(n_neighbors=2)
        tilted = TiltedPrior(prior, model, baseline, loss_fn, beta=1.0)
        opt = torch.optim.AdamW(model.trainable_parameters(), lr=1e-3)
        return AlternatingScheme(model, tilted, loss_fn, opt, TiltConfig(beta=1.0))

    g = torch.Generator()
    g.manual_seed(42)
    m1 = _make_scheme(NLLLoss()).step(generator=g)

    g = torch.Generator()
    g.manual_seed(42)
    m2 = _make_scheme(make_loss("nll")).step(generator=g)

    assert abs(m1["loss"] - m2["loss"]) < 1e-5
