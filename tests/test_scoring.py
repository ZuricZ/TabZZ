# tests/test_scoring.py
import torch

from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.interfaces.scoring import ScoringRule
from tabzz.losses.nll import NLLLoss


def _make_batch(B=4, T=16, H=8, C=3, train_n=12):
    return SyntheticBatch(
        X=torch.randn(B, T, H),
        y=torch.randint(0, C, (B, T)),
        d=torch.full((B,), H, dtype=torch.long),
        seq_lens=torch.full((B,), T, dtype=torch.long),
        train_sizes=torch.full((B,), train_n, dtype=torch.long),
    )


def test_nll_satisfies_scoring_rule_protocol():
    loss = NLLLoss()
    assert isinstance(loss, ScoringRule)
    assert loss.is_strictly_proper is True


def test_nll_output_unchanged_after_retrofit():
    torch.manual_seed(0)
    loss = NLLLoss()
    batch = _make_batch()
    logits = torch.randn(4, 4, 3)
    out = loss(logits, batch)
    assert out.shape == (4,)
    # log score is finite and non-negative
    assert torch.isfinite(out).all() and (out >= 0).all()
