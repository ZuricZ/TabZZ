import numpy as np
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


def _assert_leaves_global_rng_untouched(prior):
    torch.manual_seed(123)
    r0 = torch.rand(3)
    torch.manual_seed(123)
    prior.sample(prior.batch_size, generator=torch.Generator().manual_seed(7))
    r1 = torch.rand(3)
    assert torch.equal(r0, r1)

    np.random.seed(123)
    n0 = np.random.rand(3)
    np.random.seed(123)
    prior.sample(prior.batch_size, generator=torch.Generator().manual_seed(7))
    n1 = np.random.rand(3)
    assert np.array_equal(n0, n1)


def test_tabicl_prior_sample_leaves_global_rng_untouched():
    from tabzz.adapters.tabicl_prior import TabICLPrior

    cfg = PriorConfig(task="regression", batch_size=3, max_seq_len=32, max_features=5)
    _assert_leaves_global_rng_untouched(TabICLPrior(cfg))


def test_learnable_prior_sample_leaves_global_rng_untouched():
    from tabzz.priors.learnable_hp_prior import LearnableHPPrior

    pc = PriorConfig(task="regression", batch_size=3, max_seq_len=32, max_features=5)
    _assert_leaves_global_rng_untouched(LearnableHPPrior(LearnableHPConfig(n_jobs=1), pc))


def _always_degenerate_once():
    """True on the odd-numbered call, False on the even-numbered call.

    Each dataset's rejection `while` loop calls `is_degenerate` once to check
    the initial draw (odd call -> reject) and once more after the redraw
    (even call -> accept), so this forces exactly one resample per dataset,
    regardless of dataset order.
    """
    calls = {"n": 0}

    def _fake(X, y, train_size, min_std, task):
        calls["n"] += 1
        return calls["n"] % 2 == 1

    return _fake


def test_learnable_prior_rejection_redraw_reseeds_before_resample(monkeypatch):
    """M1: the rejection loop must call seed_all(ds_seeds[i] + 1000*attempts + 1)
    immediately before redrawing prior_type/HP values — a seed one past the
    value already used to reseed the SCM regeneration itself — so the redraw
    doesn't depend on whatever global RNG state Phase 2 left behind (which
    varies with thread scheduling under n_jobs > 1)."""
    from tabzz.priors import learnable_hp_prior as lhp

    pc = PriorConfig(task="regression", batch_size=2, max_seq_len=32, max_features=5)
    prior = lhp.LearnableHPPrior(LearnableHPConfig(n_jobs=1), pc)

    monkeypatch.setattr(lhp, "is_degenerate", _always_degenerate_once())

    seed_calls = []
    real_seed_all = lhp.seed_all

    def _spy(seed):
        seed_calls.append(seed)
        return real_seed_all(seed)

    monkeypatch.setattr(lhp, "seed_all", _spy)

    prior.sample(2, generator=torch.Generator().manual_seed(7))

    # Replay the same generator draws the implementation makes to recover the
    # ds_seeds it computed internally (seed_globals_from draws one value, then
    # ds_seeds draws batch_size values — nothing else consumes `generator`
    # itself before that point).
    g = torch.Generator().manual_seed(7)
    torch.randint(0, 2**63 - 1, (1,), generator=g)
    ds_seeds = torch.randint(0, 2**31 - 1, (2,), generator=g).tolist()

    expected_redraw_seeds = {s + 1000 * 1 + 1 for s in ds_seeds}
    assert expected_redraw_seeds <= set(seed_calls)


def test_learnable_prior_rejection_redraw_is_deterministic_across_backends(monkeypatch):
    """M1: the rejection-loop redraw must reseed per dataset (ds_seeds[i] +
    1000*attempts + 1) before resampling prior_type/HP values, so a batch with
    resamples is bit-identical for n_jobs=1 and n_jobs=2 threading — not just
    the no-rejection path already covered above."""
    from tabzz.priors import learnable_hp_prior as lhp

    pc = PriorConfig(task="regression", batch_size=4, max_seq_len=32, max_features=5)

    monkeypatch.setattr(lhp, "is_degenerate", _always_degenerate_once())
    a = lhp.LearnableHPPrior(LearnableHPConfig(n_jobs=1), pc).sample(
        4, generator=torch.Generator().manual_seed(7)
    )

    monkeypatch.setattr(lhp, "is_degenerate", _always_degenerate_once())
    b = lhp.LearnableHPPrior(LearnableHPConfig(n_jobs=2, joblib_backend="threading"), pc).sample(
        4, generator=torch.Generator().manual_seed(7)
    )

    assert torch.equal(a.X, b.X) and torch.equal(a.y, b.y)
