import time

import torch

from tabzz.adapters.scm_factory import (
    _build_scm,
    _sample_prior_type,
    generate_scm_dataset,
)

# ---------------------------------------------------------------------------
# Prior-type selection + reparam guard (deterministic)
# ---------------------------------------------------------------------------


def test_sample_prior_type_disallow_tree_is_mlp():
    for _ in range(20):
        assert (
            _sample_prior_type(allow_tree=False, reparam=False, mix_probas=(0.0, 1.0)) == "mlp_scm"
        )


def test_sample_prior_type_reparam_forces_mlp():
    # reparam=True must force MLP even when mix_probas would always pick tree.
    for _ in range(20):
        assert _sample_prior_type(allow_tree=True, reparam=True, mix_probas=(0.0, 1.0)) == "mlp_scm"


def test_sample_prior_type_mix_probas_extremes():
    assert _sample_prior_type(allow_tree=True, reparam=False, mix_probas=(0.0, 1.0)) == "tree_scm"
    assert _sample_prior_type(allow_tree=True, reparam=False, mix_probas=(1.0, 0.0)) == "mlp_scm"


def test_build_scm_returns_requested_class():
    from tabicl.prior._mlp_scm import MLPSCM
    from tabicl.prior._tree_scm import TreeSCM

    mlp = _build_scm("mlp_scm", {}, seq_len=32, num_features=4, device="cpu")
    tree = _build_scm("tree_scm", {}, seq_len=32, num_features=4, device="cpu")
    assert isinstance(mlp, MLPSCM)
    assert isinstance(tree, TreeSCM)


# ---------------------------------------------------------------------------
# TreeSCM regression: continuous targets, terminates fast (no hang)
# ---------------------------------------------------------------------------


def test_tree_regression_continuous_and_bounded():
    t0 = time.perf_counter()
    X, y, d = generate_scm_dataset(
        hp_dict={},
        seq_len=32,
        num_features=5,
        train_size=20,
        max_features=20,
        max_classes=10,
        device="cpu",
        task="regression",
        mix_probas=(0.0, 1.0),  # force tree
    )
    elapsed = time.perf_counter() - t0
    assert X.shape == (32, 20)
    assert y.shape == (32,)
    assert y.dtype == torch.float32
    assert torch.isfinite(y).all()
    assert torch.unique(y).numel() > 10  # continuous, not bucketed
    assert elapsed < 30.0  # bounded: no classification-hang


def test_tree_classification_still_valid():
    X, y, d = generate_scm_dataset(
        hp_dict={},
        seq_len=64,
        num_features=5,
        train_size=48,
        max_features=20,
        max_classes=10,
        device="cpu",
        mix_probas=(0.0, 1.0),  # force tree, default classification task
    )
    assert y.dtype == torch.int64
    assert torch.unique(y).numel() >= 2


def test_reparam_regression_runs_mlp_only():
    # With reparam=True the tree branch is suppressed; generation must still work.
    X, y, d = generate_scm_dataset(
        hp_dict={},
        seq_len=32,
        num_features=5,
        train_size=20,
        max_features=20,
        max_classes=10,
        device="cpu",
        task="regression",
        mix_probas=(0.0, 1.0),
        reparam=True,
    )
    assert y.dtype == torch.float32
    assert torch.isfinite(y).all()


def test_privileged_returns_four_tuple_aligned():
    import torch

    from tabzz.adapters.scm_factory import generate_scm_dataset

    out = generate_scm_dataset(
        hp_dict={},
        seq_len=64,
        num_features=4,
        train_size=32,
        max_features=8,
        max_classes=10,
        device="cpu",
        task="regression",
        privileged=True,
        mc_samples=8,
    )
    assert len(out) == 4
    X, y, d, f_signal = out
    assert X.shape == (64, 8)  # padded to max_features
    assert y.shape == (64,)
    assert f_signal.shape == (64,)  # aligned with y
    assert torch.isfinite(f_signal).all()
    assert y.dtype == torch.float32 and f_signal.dtype == torch.float32


def test_non_privileged_still_three_tuple():
    from tabzz.adapters.scm_factory import generate_scm_dataset

    out = generate_scm_dataset(
        hp_dict={},
        seq_len=32,
        num_features=4,
        train_size=16,
        max_features=8,
        max_classes=10,
        device="cpu",
        task="regression",
    )
    assert len(out) == 3
