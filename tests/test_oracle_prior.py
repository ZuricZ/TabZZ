"""The synthetic prior carries oracle draws aligned with y (design 2026-09-27, units 2-3)."""

import torch

from tabzz.adapters.scm_factory import generate_scm_dataset_with_oracle
from tabzz.adapters.tabicl_prior import TabICLPrior
from tabzz.config.base import PriorConfig
from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.utils.batch_rows import detach_batch, split_query_rows
from tabzz.utils.seed import seed_all


def _gen(**kw):
    seed_all(0)
    return generate_scm_dataset_with_oracle(
        hp_dict={"noise_std": 0.0},
        seq_len=64,
        num_features=4,
        train_size=32,
        max_features=6,
        device="cpu",
        n_oracle=6,
        **kw,
    )


def test_zero_noise_oracle_equals_training_target_mlp():
    # Validates the target-space mapping against the generator's own y transform.
    X, y, d, y_orc = _gen(allow_tree=False)
    assert y_orc.shape == (64, 6)
    assert torch.allclose(y_orc, y.unsqueeze(-1).expand_as(y_orc), atol=1e-4)


def test_zero_noise_oracle_equals_training_target_tree():
    X, y, d, y_orc = _gen(mix_probas=(0.0, 1.0))
    assert torch.allclose(y_orc, y.unsqueeze(-1).expand_as(y_orc), atol=1e-4)


def test_prior_attaches_oracle_draws_only_when_asked():
    g = torch.Generator().manual_seed(0)
    on = TabICLPrior(PriorConfig(task="regression", batch_size=2, max_seq_len=48, oracle_samples=4))
    off = TabICLPrior(PriorConfig(task="regression", batch_size=2, max_seq_len=48))
    b_on = on.sample(2, generator=g)
    assert b_on.y_oracle is not None and b_on.y_oracle.shape == (2, 48, 4)
    assert off.sample(2, generator=torch.Generator().manual_seed(0)).y_oracle is None


def _batch_with_oracle() -> SyntheticBatch:
    y = torch.rand(2, 20)
    return SyntheticBatch(
        X=torch.rand(2, 20, 3),
        y=y,
        d=torch.full((2,), 3),
        seq_lens=torch.full((2,), 20),
        train_sizes=torch.full((2,), 8),
        task="regression",
        y_oracle=y.unsqueeze(-1).expand(2, 20, 5).clone(),
    )


def test_split_query_rows_keeps_oracle_aligned():
    score, loss = split_query_rows(_batch_with_oracle(), torch.Generator().manual_seed(0))
    for part in (score, loss):
        assert part.y_oracle.shape[:2] == part.y.shape
        assert torch.equal(part.y_oracle[..., 0], part.y)


def test_detach_keeps_oracle():
    b = detach_batch(_batch_with_oracle())
    assert b.y_oracle is not None and not b.y_oracle.requires_grad


def test_oracle_generation_reports_generator_info():
    mlp: dict = {}
    _gen(allow_tree=False, info=mlp)
    assert mlp["prior_type"] == "mlp_scm" and isinstance(mlp["is_causal"], bool)
    tree: dict = {}
    _gen(mix_probas=(0.0, 1.0), info=tree)
    assert tree == {"prior_type": "tree_scm", "is_causal": False}


def test_prior_records_oracle_info_per_dataset():
    cfg = PriorConfig(task="regression", batch_size=3, max_seq_len=48, oracle_samples=4)
    on = TabICLPrior(cfg)
    on.sample(3, generator=torch.Generator().manual_seed(0))
    assert len(on.last_oracle_info) == 3
    assert all(i["prior_type"] in ("mlp_scm", "tree_scm") for i in on.last_oracle_info)
    off = TabICLPrior(PriorConfig(task="regression", batch_size=2, max_seq_len=48))
    off.sample(2, generator=torch.Generator().manual_seed(0))
    assert off.last_oracle_info == []
