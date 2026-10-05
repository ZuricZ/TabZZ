import re
import time
from pathlib import Path

import pytest
import torch

from tabzz.adapters.tabicl_prior import TabICLPrior
from tabzz.config.base import PriorConfig
from tabzz.interfaces.dataset import SyntheticBatch

_TABICL_IMPORT_RE = re.compile(r"^\s*(from tabicl\b|import tabicl\b)", re.MULTILINE)


def test_adapter_seam_no_tabicl_import_outside_adapters():
    """I6: only src/tabzz/adapters/ may import from the vendored tabicl package.

    Mirrors the audit's verification grep: `from tabicl` / `import tabicl` must
    not appear in src, tests or experiments outside src/tabzz/adapters/.
    """
    repo_root = Path(__file__).resolve().parents[1]
    offenders = []
    for top in ("src", "tests", "experiments"):
        for path in (repo_root / top).rglob("*.py"):
            rel = path.relative_to(repo_root).as_posix()
            if rel.startswith("src/tabzz/adapters/"):
                continue
            if _TABICL_IMPORT_RE.search(path.read_text(encoding="utf-8")):
                offenders.append(rel)
    assert offenders == []


@pytest.fixture
def tiny_prior():
    cfg = PriorConfig(batch_size=4, max_features=8, max_seq_len=64)
    return TabICLPrior(cfg, device="cpu")


def test_tabicl_prior_sample_shapes(tiny_prior):
    g = torch.Generator()
    g.manual_seed(0)
    batch = tiny_prior.sample(4, generator=g)
    assert isinstance(batch, SyntheticBatch)
    assert batch.X.shape[0] == 4
    assert batch.y.shape[0] == 4
    assert batch.d.shape == (4,)
    assert batch.train_sizes.shape == (4,)


def test_tabicl_prior_train_test_sizes(tiny_prior):
    g = torch.Generator()
    g.manual_seed(1)
    batch = tiny_prior.sample(4, generator=g)
    for i in range(4):
        n_train = int(batch.train_sizes[i].item())
        seq_len = int(batch.seq_lens[i].item())
        assert 1 <= n_train < seq_len


def test_tabicl_prior_regression_continuous_and_bounded():
    cfg = PriorConfig(batch_size=3, max_features=8, max_seq_len=32, task="regression")
    prior = TabICLPrior(cfg, device="cpu")
    g = torch.Generator()
    g.manual_seed(0)
    t0 = time.perf_counter()
    batch = prior.sample(3, generator=g)
    elapsed = time.perf_counter() - t0
    assert batch.task == "regression"
    assert batch.X.shape == (3, 32, 8)
    assert batch.y.shape == (3, 32)
    assert batch.y.dtype == torch.float32
    assert torch.isfinite(batch.y).all()
    assert torch.unique(batch.y).numel() > 10  # continuous, not bucketed
    assert elapsed < 60.0  # bounded: no classification hang


def test_tabicl_prior_generator_advances_across_calls():
    """Consecutive calls on the SAME generator yield different batches.

    The generator is a stream: each sample() draws a fresh seed from it (not its
    constant initial_seed()), so back-to-back calls must not repeat the batch.
    """
    cfg = PriorConfig(batch_size=3, max_features=8, max_seq_len=32, task="regression")
    prior = TabICLPrior(cfg, device="cpu")
    g = torch.Generator()
    g.manual_seed(7)
    b1 = prior.sample(3, generator=g)
    b2 = prior.sample(3, generator=g)
    assert not torch.equal(b1.X, b2.X)
    assert not torch.equal(b1.y, b2.y)


def test_tabicl_prior_same_seed_reproduces_batch_sequence():
    """Two generators seeded identically produce identical batch sequences.

    Reproducibility contract: a run is fully determined by the generator's seed,
    including through Python's random RNG (which the vendored MLPSCM uses). Tested
    on the classification path; the regression path's optional TreeSCM datasets
    fit sklearn trees with n_jobs=-1 and are nondeterministic by construction.
    """
    cfg = PriorConfig(batch_size=3, max_features=8, max_seq_len=32)  # classification
    prior = TabICLPrior(cfg, device="cpu")

    ga = torch.Generator()
    ga.manual_seed(42)
    seq_a = [prior.sample(3, generator=ga) for _ in range(2)]

    gb = torch.Generator()
    gb.manual_seed(42)
    seq_b = [prior.sample(3, generator=gb) for _ in range(2)]

    for a, b in zip(seq_a, seq_b, strict=True):
        assert torch.equal(a.X, b.X)
        assert torch.equal(a.y, b.y)


from tabzz.adapters.tabicl_model import TabICLModel
from tabzz.config.base import ModelConfig


@pytest.fixture
def tiny_model():
    cfg = ModelConfig.tiny()
    return TabICLModel(cfg, device="cpu")


def test_tabicl_model_forward_shape(tiny_model, tiny_prior):
    g = torch.Generator()
    g.manual_seed(2)
    batch = tiny_prior.sample(4, generator=g)
    tiny_model.module.train()
    logits = tiny_model.forward_train(batch)
    B = batch.X.shape[0]
    assert logits.shape[0] == B
    assert logits.shape[2] == ModelConfig.tiny().max_classes
    assert logits.requires_grad


@pytest.mark.slow
def test_tabicl_model_eval_no_grad(tiny_model, tiny_prior):
    g = torch.Generator()
    g.manual_seed(3)
    batch = tiny_prior.sample(4, generator=g)
    tiny_model.module.eval()
    with torch.no_grad():
        logits = tiny_model.forward_train(batch)
    assert not logits.requires_grad
