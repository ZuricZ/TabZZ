"""ReplayPrior: each batch comes whole from one source, chosen by a seeded draw."""

import pytest
import torch

from tabzz.priors.replay_prior import ReplayPrior
from tests.helpers import RegressionMockPrior


def _mix(frac: float = 0.5) -> tuple[ReplayPrior, RegressionMockPrior, RegressionMockPrior]:
    real = RegressionMockPrior(batch_size=4, seq_len=32)
    synth = RegressionMockPrior(batch_size=4, seq_len=16)  # distinguishable by T
    return ReplayPrior(real, synth, synthetic_frac=frac), real, synth


def test_batches_are_homogeneous_and_split_by_fraction():
    prior, real, synth = _mix(0.5)
    g = torch.Generator().manual_seed(0)
    shapes = [prior.sample(4, generator=g).X.shape[1] for _ in range(400)]
    assert set(shapes) == {32, 16}
    assert real.calls + synth.calls == 400
    assert 160 < synth.calls < 240
    assert prior.last_source in ("real", "synthetic")


def test_deterministic_given_generator():
    a, _, _ = _mix()
    b, _, _ = _mix()
    ga, gb = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)
    for _ in range(10):
        assert torch.equal(a.sample(4, generator=ga).X, b.sample(4, generator=gb).X)


@pytest.mark.parametrize("frac, expect", [(0.0, 32), (1.0, 16)])
def test_extreme_fractions_use_one_source(frac, expect):
    prior, _, _ = _mix(frac)
    g = torch.Generator().manual_seed(0)
    assert {prior.sample(4, generator=g).X.shape[1] for _ in range(20)} == {expect}


def test_exposes_batch_size_and_rejects_bad_fraction():
    prior, _, _ = _mix()
    assert prior.batch_size == 4
    with pytest.raises(ValueError, match="synthetic_frac"):
        ReplayPrior(RegressionMockPrior(), RegressionMockPrior(), synthetic_frac=1.5)
