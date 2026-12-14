import pytest
import torch

from tabzz.utils.batch_rows import detach_batch, select_query_rows, split_query_rows
from tests.helpers import RegressionMockPrior


def _batch(T=32, frac=0.5):
    g = torch.Generator().manual_seed(0)
    return RegressionMockPrior(batch_size=3, seq_len=T, train_frac=frac).sample(3, generator=g)


def test_split_query_rows_disjoint_and_keeps_context():
    b = _batch()
    n = int(b.train_sizes.min())
    g = torch.Generator().manual_seed(1)
    score, loss = split_query_rows(b, g)
    # Context rows identical and first in both.
    assert torch.equal(score.X[:, :n], b.X[:, :n]) and torch.equal(loss.X[:, :n], b.X[:, :n])

    # Query rows partition the original query rows (match by row content).
    def rows(x):
        return {tuple(r.tolist()) for r in x[0, n:]}

    s, l_ = rows(score.X), rows(loss.X)
    assert s.isdisjoint(l_)
    assert s | l_ == rows(b.X)
    assert int(score.train_sizes.min()) == n and int(loss.train_sizes.min()) == n


def test_split_query_rows_needs_two_rows():
    b = _batch(T=32, frac=0.97)  # 31 context rows -> 1 query row
    with pytest.raises(ValueError, match="query rows"):
        split_query_rows(b, torch.Generator().manual_seed(0))


def test_select_query_rows_preserves_grad():
    b = _batch()
    X = b.X.clone().requires_grad_(True)
    from dataclasses import replace

    b = replace(b, X=X)
    n = int(b.train_sizes.min())
    sub = select_query_rows(b, torch.tensor([n, n + 2]))
    sub.X.sum().backward()
    assert X.grad is not None and X.grad.abs().sum() > 0


def test_detach_batch():
    b = _batch()
    from dataclasses import replace

    b = replace(b, X=b.X.clone().requires_grad_(True))
    assert not detach_batch(b).X.requires_grad
