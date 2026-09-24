import torch

from tabzz.config.base import LearnableHPConfig, PriorConfig


def _batches(prior, seed, n=3):
    g = torch.Generator().manual_seed(seed)
    return [prior.sample(prior.batch_size, generator=g) for _ in range(n)]


def _same(a, b):
    return all(torch.equal(x.X, y.X) and torch.equal(x.y, y.y) for x, y in zip(a, b, strict=True))


def test_tabicl_prior_bit_identical():
    from tabzz.adapters.tabicl_prior import TabICLPrior

    cfg = PriorConfig(task="regression", batch_size=3, max_seq_len=32, max_features=5)
    assert _same(_batches(TabICLPrior(cfg), 7), _batches(TabICLPrior(cfg), 7))


def test_learnable_prior_bit_identical_serial_and_threaded():
    from tabzz.priors.learnable_hp_prior import LearnableHPPrior

    pc = PriorConfig(task="regression", batch_size=3, max_seq_len=32, max_features=5)
    a = _batches(LearnableHPPrior(LearnableHPConfig(n_jobs=1), pc), 7)
    b = _batches(LearnableHPPrior(LearnableHPConfig(n_jobs=1), pc), 7)
    c = _batches(LearnableHPPrior(LearnableHPConfig(n_jobs=2, joblib_backend="threading"), pc), 7)
    assert _same(a, b) and _same(a, c)
