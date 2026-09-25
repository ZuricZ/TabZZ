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


def test_regression_targets_standardized_on_train_rows():
    """F15: train rows have mean 0 / sd 1; test rows don't enter the statistics."""
    torch.manual_seed(0)
    X, y, d = generate_scm_dataset(hp_dict={}, seq_len=64, num_features=4, train_size=40,
                                   max_features=5, max_classes=2, device="cpu", task="regression")
    ytr = y[:40]
    assert abs(float(ytr.mean())) < 1e-4 and abs(float(ytr.std(unbiased=False)) - 1.0) < 1e-3


def test_restandardize_is_differentiable_and_safe_on_constant():
    from tabzz.adapters.scm_factory import restandardize_by_train

    y = torch.randn(20, requires_grad=True)
    restandardize_by_train(y, 10).sum().backward()
    assert y.grad is not None
    c = restandardize_by_train(torch.full((20,), 3.0), 10)
    assert torch.isfinite(c).all() and float(c.abs().max()) == 0.0
