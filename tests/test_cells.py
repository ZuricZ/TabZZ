"""Tests for the settings-level cell priors (E3, RTFM-style tilt)."""

import pytest
import torch

from tabzz.adapters.tabicl_prior import TabICLPrior
from tabzz.config.base import PriorConfig
from tabzz.priors.cells import hp_bin_edges, make_cell_priors


def _cfg():
    return PriorConfig(task="regression", batch_size=2, max_seq_len=32, max_features=4)


def test_bin_edges_are_increasing_terciles():
    e = hp_bin_edges(n_draws=300, seed=0)
    for k in ("noise_std", "init_std"):
        lo, hi = e[k]
        assert lo < hi


def test_eighteen_cells():
    edges = {"noise_std": (0.01, 0.1), "init_std": (0.5, 1.5)}
    cells = make_cell_priors(_cfg(), "cpu", edges=edges)
    assert len(cells) == 18
    assert "mlp_n0_i0" in cells and "tree_n2_i2" in cells


def test_cell_filter_restricts_hps():
    edges = hp_bin_edges(n_draws=300, seed=0)
    cells = make_cell_priors(_cfg(), "cpu", edges=edges)
    p = cells["mlp_n2_i0"]
    p.sample(2, generator=torch.Generator().manual_seed(0))
    for hp in p.last_hps:
        assert hp["noise_std"] > edges["noise_std"][1]
        assert hp["init_std"] <= edges["init_std"][0]


def test_cell_prior_impossible_filter_raises():
    p = TabICLPrior(_cfg(), "cpu", hp_filter=lambda hp: False, max_hp_tries=20)
    with pytest.raises(RuntimeError, match="hp_filter"):
        p.sample(2, generator=torch.Generator().manual_seed(0))
