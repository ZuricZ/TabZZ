import pytest
import torch

from tabzz.config.base import LearnableHPConfig
from tabzz.priors.family_mixture import FamilyMixturePrior
from tabzz.priors.tilted_prior import WeightedBatch
from tabzz.training.scheme.adversaries import (
    AdversaryContext,
    FamilyMixtureAdversary,
    NoAdversary,
    ReinforceHPAdversary,
    ReweightAdversary,
)
from tests.helpers import RegressionMockPrior


def _wb(g, valid=None, log_prob=None, family=None):
    gen = torch.Generator().manual_seed(0)
    b = RegressionMockPrior(batch_size=len(g)).sample(len(g), generator=gen)
    g = torch.tensor(g, dtype=torch.float32)
    return WeightedBatch(
        batch=b,
        weights=torch.full_like(g, 1 / len(g)),
        excess=g,
        valid=None if valid is None else torch.tensor(valid),
        log_prob=log_prob,
        meta={"family": family},
    )


def test_no_and_reweight_modes():
    p = RegressionMockPrior()
    assert NoAdversary(p).mode == "closed_form" and not NoAdversary(p).within_batch_tilt
    assert ReweightAdversary(p).within_batch_tilt
    assert NoAdversary(p).step(AdversaryContext(None, None, [], 0)) == {}


class _PhiPrior(torch.nn.Module):
    """Minimal learnable prior: phi dict + phi_0 + reparam flag."""

    def __init__(self):
        super().__init__()
        self.phi = torch.nn.ParameterDict({"a_logits": torch.nn.Parameter(torch.zeros(3))})
        self.phi_0 = {"a_logits": torch.zeros(3)}
        self.reparam = False
        self.batch_size = 4

    def sample(self, n, *, generator):
        return RegressionMockPrior(batch_size=n).sample(n, generator=generator)

    def log_prob(self, batch):
        return torch.log_softmax(self.phi["a_logits"], 0)[:1].expand(4)


def test_reinforce_moves_phi_toward_high_g():
    prior = _PhiPrior()
    opt = torch.optim.Adam(prior.parameters(), lr=0.1, weight_decay=0.0)
    adv = ReinforceHPAdversary(prior, opt, LearnableHPConfig(entropy_weight=0.0))
    assert adv.mode == "reinforce"
    lp = torch.log_softmax(prior.phi["a_logits"], 0)[torch.tensor([0, 0, 1, 1])]
    wb = _wb([1.0, 1.0, 0.0, 0.0], log_prob=lp)
    wb.beta = 1.0
    adv.step(AdversaryContext(None, None, [wb], 0))
    assert prior.phi["a_logits"][0] > prior.phi["a_logits"][1]


def test_reinforce_all_invalid_is_noop():
    prior = _PhiPrior()
    before = prior.phi["a_logits"].detach().clone()
    opt = torch.optim.Adam(prior.parameters(), lr=0.1, weight_decay=0.0)
    adv = ReinforceHPAdversary(prior, opt, LearnableHPConfig(entropy_weight=0.0))
    lp = torch.log_softmax(prior.phi["a_logits"], 0)[torch.tensor([0, 1, 2, 0])]
    wb = _wb([0.0, 0.0, 0.0, 0.0], valid=[False] * 4, log_prob=lp)
    m = adv.step(AdversaryContext(None, None, [wb], 0))
    assert torch.equal(prior.phi["a_logits"].detach(), before)
    assert m["n_valid"] == 0


def test_reinforce_empty_context_is_noop():
    prior = _PhiPrior()
    before = prior.phi["a_logits"].detach().clone()
    opt = torch.optim.Adam(prior.parameters(), lr=0.1, weight_decay=0.0)
    adv = ReinforceHPAdversary(prior, opt, LearnableHPConfig(entropy_weight=0.0))
    m = adv.step(AdversaryContext(None, None, [], 0))
    assert torch.equal(prior.phi["a_logits"].detach(), before)
    assert m["n_valid"] == 0


def test_family_adversary_upweights_high_regret_family():
    fams = {"a": RegressionMockPrior(batch_size=4), "b": RegressionMockPrior(batch_size=4)}
    prior = FamilyMixturePrior(fams)
    adv = FamilyMixtureAdversary(prior, ema=1.0, ess_target_frac=0.9)
    batches = [_wb([0.5] * 4, family="a"), _wb([0.0, 0.1, 0.0, 0.1], family="b")]
    adv.step(AdversaryContext(None, None, batches, 0))
    p = prior.probs()
    assert p[prior.names.index("a")] > p[prior.names.index("b")]


def test_family_adversary_returns_gbar_metrics():
    """gbar_<family> diagnostics are logged alongside pi_/family_beta (2026-10-04 ruling)."""
    fams = {"a": RegressionMockPrior(batch_size=4), "b": RegressionMockPrior(batch_size=4)}
    prior = FamilyMixturePrior(fams)
    adv = FamilyMixtureAdversary(prior, ema=1.0, ess_target_frac=0.9)
    batches = [_wb([0.5] * 4, family="a"), _wb([0.0, 0.1, 0.0, 0.1], family="b")]
    m = adv.step(AdversaryContext(None, None, batches, 0))
    assert m["gbar_a"] == pytest.approx(0.5)
    assert m["gbar_b"] == pytest.approx(0.05)


def test_family_adversary_unseen_family_finite():
    fams = {n: RegressionMockPrior(batch_size=4) for n in ("a", "b", "c")}
    prior = FamilyMixturePrior(fams)
    adv = FamilyMixtureAdversary(prior)
    adv.step(AdversaryContext(None, None, [_wb([0.5] * 4, family="a")], 0))
    assert torch.isfinite(prior.probs()).all()
    adv.reset()
    assert torch.allclose(prior.probs(), torch.full((3,), 1 / 3))


def test_family_mixture_prior_device_matches_first_family():
    """FamilyMixturePrior.device mirrors ReplayPrior.device: validator wiring
    in run_experiment.py reads it to pick the device for validation batches.
    """
    from tabzz.adapters.tabicl_prior import TabICLPrior
    from tabzz.config.base import PriorConfig

    cfg = PriorConfig(task="regression", batch_size=2, max_seq_len=32)
    fams = {
        "mlp": TabICLPrior(cfg, device="cpu"),
        "tree": TabICLPrior(cfg, device="cpu"),
    }
    prior = FamilyMixturePrior(fams)
    assert prior.device == "cpu"


def test_family_prior_samples_one_family_per_batch():
    fams = {"a": RegressionMockPrior(batch_size=2), "b": RegressionMockPrior(batch_size=2)}
    prior = FamilyMixturePrior(fams)
    prior.logits = torch.tensor([10.0, -10.0])
    prior.sample(2, generator=torch.Generator().manual_seed(0))
    assert prior.last_family == "a" and fams["a"].calls == 1 and fams["b"].calls == 0
