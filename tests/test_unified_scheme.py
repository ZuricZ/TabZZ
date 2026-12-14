import pytest
import torch

from tabzz.config.base import LearnableHPConfig, SchemeConfig
from tabzz.losses.registry import make_loss
from tabzz.priors.baselines import OracleBaseline, ProgressBaseline
from tabzz.priors.rewards import RegretReward
from tabzz.training.scheme.adversaries import (
    Adversary,
    NoAdversary,
    ReinforceHPAdversary,
    ReweightAdversary,
)
from tabzz.training.scheme.unified import TrainingScheme, validate_combination
from tests.helpers import RegressionMockPrior, tiny_regression_model


def _scheme(adversary_cls=ReweightAdversary, prior=None, baseline=None, make_anchor=None, **cfg_kw):
    torch.manual_seed(0)
    model = tiny_regression_model()
    loss_fn = make_loss("crps", num_quantiles=999)
    prior = prior or RegressionMockPrior(batch_size=4)
    reward = RegretReward(loss_fn, baseline or OracleBaseline(loss_fn))
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=1e-3, weight_decay=0.0)
    cfg = SchemeConfig(init="scratch", **cfg_kw)
    anchor = make_anchor(model) if make_anchor is not None else None
    return TrainingScheme(model, adversary_cls(prior), reward, loss_fn, opt, cfg, anchor=anchor)


def test_each_batch_trains_exactly_once():
    """F1: k batches are scored per refresh, each trains once; no reuse."""
    prior = RegressionMockPrior(batch_size=4)
    s = _scheme(prior=prior, reward_refresh_every=3)
    g = torch.Generator().manual_seed(0)
    seen = []
    for _ in range(6):
        m = s.step(g)
        seen.append(m["refreshed"])
    assert prior.calls == 6
    assert seen == [True, False, False, True, False, False]


def test_none_adversary_uniform_weights():
    s = _scheme(adversary_cls=NoAdversary)
    s.step(torch.Generator().manual_seed(0))
    assert s._last.weights.allclose(torch.full((4,), 0.25))


def test_resample_weighting_runs():
    s = _scheme(weighting="resample")
    m = s.step(torch.Generator().manual_seed(0))
    assert torch.isfinite(torch.tensor(m["loss"]))


def test_scheme_reports_beta_saturation():
    m = _scheme().step(torch.Generator().manual_seed(0))
    keys = (
        "loss",
        "mean_excess",
        "beta",
        "beta_saturated",
        "ess_frac",
        "ess_frac_valid",
        "valid_frac",
        "refreshed",
    )
    for k in keys:
        assert k in m


def test_scheme_reports_grad_norm_and_w_max():
    """Diagnostics logged for the wrap-up runs (controller ruling 2026-10-04)."""
    s = _scheme(adversary_cls=NoAdversary)
    m = s.step(torch.Generator().manual_seed(0))
    assert "grad_norm" in m and "w_max" in m
    assert m["w_max"] == pytest.approx(1.0)


def test_ess_frac_valid_equals_ess_frac_when_all_valid():
    """M2: with no invalid datasets, ess_frac_valid is exactly ess_frac."""
    m = _scheme().step(torch.Generator().manual_seed(0))
    assert m["ess_frac_valid"] == pytest.approx(m["ess_frac"])


def test_anchor_refresh_every_resnapshots_reference_after_step():
    """M7: with anchor='l2sp' and anchor_refresh_every=1, the anchor's
    reference is re-snapshotted to the post-step parameters every step."""
    from tabzz.training.scheme.anchors import L2SPAnchor

    s = _scheme(
        make_anchor=lambda model: L2SPAnchor(model, gamma=0.1),
        anchor="l2sp",
        gamma=0.1,
        anchor_refresh_every=1,
    )
    s.step(torch.Generator().manual_seed(0))
    current = [p.detach() for p in s.model.trainable_parameters()]
    for r, p in zip(s.anchor.ref, current, strict=True):
        assert torch.equal(r, p)


def test_ess_frac_valid_ignores_the_invalid_datasets_weight():
    """M2: ess_frac_valid renormalizes over valid datasets only, so it matches
    ess_fraction on the valid-only weights (not the whole-batch weights, which
    give the invalid dataset's g=0 weight a share of the mass)."""
    from tabzz.priors.tilt import ess_fraction

    class HalfInvalid(OracleBaseline):
        def __call__(self, batch):
            out = super().__call__(batch)
            valid = torch.ones(out.shape[0], dtype=torch.bool)
            valid[0] = False
            self.last_valid = valid
            return out

    loss_fn = make_loss("crps", num_quantiles=999)
    s = _scheme(baseline=HalfInvalid(loss_fn))
    m = s.step(torch.Generator().manual_seed(0))
    wb = s._last
    assert wb.valid is not None and not wb.valid.all()
    w_valid = wb.weights[wb.valid]
    w_valid = w_valid / w_valid.sum()
    expected = ess_fraction(w_valid)
    assert m["ess_frac_valid"] == pytest.approx(expected)


def test_scheme_all_invalid_batch_trains():
    """Review focus 1: every dataset unscorable -> uniform weights, finite loss."""

    class AllInvalid(OracleBaseline):
        def __call__(self, batch):
            out = super().__call__(batch)
            self.last_valid = torch.zeros(out.shape[0], dtype=torch.bool)
            return out

    loss_fn = make_loss("crps", num_quantiles=999)
    s = _scheme(baseline=AllInvalid(loss_fn))
    m = s.step(torch.Generator().manual_seed(0))
    assert m["valid_frac"] == 0.0 and torch.isfinite(torch.tensor(m["loss"]))
    assert s._last.weights.allclose(torch.full((4,), 0.25))


def test_progress_baseline_is_driven():
    """F9: ProgressBaseline gets update() every step via Reward.observe."""
    make_loss("crps", num_quantiles=999)
    base = ProgressBaseline()
    s = _scheme(baseline=base)
    s.step(torch.Generator().manual_seed(0))
    assert base._ema is not None


class _LearnablePhiPrior(RegressionMockPrior, torch.nn.Module):
    def __init__(self):
        torch.nn.Module.__init__(self)  # Module first: its __setattr__ needs _parameters
        RegressionMockPrior.__init__(self, batch_size=4)
        self.phi = torch.nn.ParameterDict({"a_logits": torch.nn.Parameter(torch.zeros(3))})
        self.phi_0 = {"a_logits": torch.zeros(3)}
        self.reparam = False

    def log_prob(self, batch):
        idx = torch.randint(0, 3, (batch.X.shape[0],))
        return torch.log_softmax(self.phi["a_logits"], 0)[idx]


def test_reshape_hp_phi_moves_only_on_refresh():
    """Review focus 5: φ steps only at refresh (fresh log-prob graphs)."""
    prior = _LearnablePhiPrior()
    opt_phi = torch.optim.Adam(prior.parameters(), lr=0.05, weight_decay=0.0)

    def make_adv(p):
        return ReinforceHPAdversary(p, opt_phi, LearnableHPConfig(entropy_weight=0.0))

    s = _scheme(adversary_cls=make_adv, prior=prior, reward_refresh_every=3, cross_fit=False)
    g = torch.Generator().manual_seed(0)
    snaps = []
    for _ in range(6):
        s.step(g)
        snaps.append(prior.phi["a_logits"].detach().clone())
    assert torch.equal(snaps[0], snaps[1]) and torch.equal(snaps[1], snaps[2])
    assert torch.equal(snaps[3], snaps[4]) and torch.equal(snaps[4], snaps[5])
    assert not torch.equal(snaps[2], snaps[3])


def test_theta_frozen_during_refresh_adversary_step():
    prior = _LearnablePhiPrior()
    opt_phi = torch.optim.Adam(prior.parameters(), lr=0.05, weight_decay=0.0)
    seen = {}

    class Spy(ReinforceHPAdversary):
        def step(self, ctx):
            seen["frozen"] = all(not p.requires_grad for p in ctx.model.trainable_parameters_all())
            return super().step(ctx)

    s = _scheme(
        adversary_cls=lambda p: Spy(p, opt_phi, LearnableHPConfig(entropy_weight=0.0)),
        prior=prior,
        cross_fit=False,
    )
    s.model.trainable_parameters_all = lambda: list(s._theta_params)
    s.step(torch.Generator().manual_seed(0))
    assert seen["frozen"] is True
    assert all(p.requires_grad for p in s._theta_params)


def test_cross_fit_requires_two_query_rows():
    s = _scheme(prior=RegressionMockPrior(batch_size=4, seq_len=32, train_frac=0.97))
    with pytest.raises(ValueError, match="query rows"):
        s.step(torch.Generator().manual_seed(0))


def test_validate_combination_rejects_pathwise_without_differentiable_reward():
    class PathwiseStub(Adversary):
        mode = "pathwise"

    loss_fn = make_loss("crps", num_quantiles=999)
    adversary = PathwiseStub(RegressionMockPrior(batch_size=4))
    reward = RegretReward(loss_fn, OracleBaseline(loss_fn))
    with pytest.raises(ValueError, match="pathwise"):
        validate_combination(adversary, reward, SchemeConfig(init="scratch"))


def test_validate_combination_rejects_reinforce_without_log_prob():
    prior = RegressionMockPrior(batch_size=4)
    opt_phi = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=0.05)
    adversary = ReinforceHPAdversary(prior, opt_phi, LearnableHPConfig())
    loss_fn = make_loss("crps", num_quantiles=999)
    reward = RegretReward(loss_fn, OracleBaseline(loss_fn))
    with pytest.raises(ValueError, match="log_prob"):
        validate_combination(adversary, reward, SchemeConfig(init="scratch"))


def test_fixed_beta_reported_exactly():
    """Fixed-mode beta is reported exactly as configured, not solved."""
    s = _scheme(beta_mode="fixed", beta=2.5)
    m = s.step(torch.Generator().manual_seed(0))
    assert m["beta"] == 2.5


class _SpreadBaseline:
    """Reference that varies across datasets, so g (and the tilt) is non-uniform."""

    def __call__(self, batch):
        n = int(batch.train_sizes.min())
        return -batch.y[:, n:].mean(dim=1)


class _RecordingPrior(RegressionMockPrior):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.ys = []

    def sample(self, batch_size, *, generator):
        b = super().sample(batch_size, generator=generator)
        self.ys.append(b.y.clone())
        return b


def test_uniform_and_tilt_arms_draw_identical_batches():
    """Same seed ⇒ same data in both arms; only the weights differ (design 2026-09-27)."""
    pu, pt = _RecordingPrior(batch_size=4), _RecordingPrior(batch_size=4)
    su = _scheme(adversary_cls=NoAdversary, prior=pu, reward_refresh_every=2)
    st = _scheme(prior=pt, baseline=_SpreadBaseline(), reward_refresh_every=2)
    gu, gt = torch.Generator().manual_seed(7), torch.Generator().manual_seed(7)
    for _ in range(4):
        su.step(gu)
        st.step(gt)
    assert len(pu.ys) == len(pt.ys) == 4
    assert all(torch.equal(a, b) for a, b in zip(pu.ys, pt.ys, strict=True))


def test_step_reports_weighted_and_unweighted_reference():
    m = _scheme(baseline=_SpreadBaseline()).step(torch.Generator().manual_seed(0))
    assert {"ref_mean", "ref_w", "g_w"} <= m.keys()
    assert m["ref_w"] != pytest.approx(m["ref_mean"])


def test_running_mode_weights_not_batch_normalized():
    s = _scheme(beta_mode="running", calib_batches=4, running_window=8)
    m = s.step(torch.Generator().manual_seed(0))
    for k in ("log_z", "cap_frac", "khat"):
        assert k in m
    assert m["beta"] > 0
    assert float(s._last.weights.sum()) != pytest.approx(1.0, abs=1e-9)


def test_running_mode_keeps_batch_stream_identical():
    """Calibration draws from its own generator: tilt and uniform arms see the same batches."""
    p_tilt, p_uni = RegressionMockPrior(batch_size=4), RegressionMockPrior(batch_size=4)
    s_tilt = _scheme(prior=p_tilt, beta_mode="running", calib_batches=3)
    s_uni = _scheme(adversary_cls=NoAdversary, prior=p_uni)
    g1, g2 = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
    for _ in range(3):
        s_tilt.step(g1)
        s_uni.step(g2)
    assert torch.equal(s_tilt._last.batch.y, s_uni._last.batch.y)


def test_running_state_roundtrip():
    s = _scheme(beta_mode="running", calib_batches=2, reward_refresh_every=1)
    s.step(torch.Generator().manual_seed(0))
    state = s.state_dict()
    t = _scheme(beta_mode="running", calib_batches=2, reward_refresh_every=1)
    t.load_state_dict(state)
    n_s, n_t = s.tilted._normalizer, t.tilted._normalizer
    assert n_t is not None and n_t.beta == n_s.beta and n_t.log_z == n_s.log_z
