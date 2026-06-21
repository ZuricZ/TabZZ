import joblib
import numpy as np
import torch
import torch.nn as nn
from tabicl.prior._dataset import Prior

# vendored TabICL imports — only adapters/ may import from third_party
from tabicl.prior._mlp_scm import MLPSCM
from tabicl.prior._reg2cls import Reg2Cls
from tabicl.prior._tree_scm import TreeSCM
from torch import Tensor

from tabzz.adapters.privileged_labels import mlp_signal_labels, standardize_like_y


def _sample_prior_type(allow_tree: bool, reparam: bool, mix_probas: tuple[float, float]) -> str:
    """Choose an SCM type for one dataset.

    Args:
        allow_tree: If False, always return "mlp_scm".
        reparam: If True, force "mlp_scm". TreeSCM fits sklearn trees and is not
            differentiable, so it cannot participate in the pathwise (Phase B)
            gradient route.
        mix_probas: (p_mlp, p_tree) selection probabilities when tree is allowed.

    Returns:
        Either "mlp_scm" or "tree_scm".
    """
    # TODO(reparam): when Phase B is wired, the reparam branch must route to
    # DifferentiableMLPSCM (differentiable_scm.py), not plain MLPSCM. See plan
    # silly-wishing-wind.md and LearnableHPPrior.unfreeze_reparam.
    if reparam or not allow_tree:
        return "mlp_scm"
    return str(np.random.choice(["mlp_scm", "tree_scm"], p=list(mix_probas)))


def _build_scm(
    prior_type: str, hp_dict: dict, seq_len: int, num_features: int, device: str
) -> nn.Module:
    """Construct one MLPSCM or TreeSCM from sampled HPs.

    Args:
        prior_type: "mlp_scm" or "tree_scm".
        hp_dict: HP values (Python scalars/objects) with sensible fallbacks.
        seq_len: Total sequence length (train + test rows).
        num_features: Number of active features for this dataset.
        device: Torch device string.

    Returns:
        An un-run SCM nn.Module whose ``__call__`` returns (X, y).

    Raises:
        ValueError: If prior_type is unknown.
    """
    if prior_type == "mlp_scm":
        return MLPSCM(
            seq_len=seq_len,
            num_features=num_features,
            is_causal=hp_dict.get("is_causal", True),
            num_causes=hp_dict.get("num_causes", 10),
            y_is_effect=hp_dict.get("y_is_effect", True),
            in_clique=hp_dict.get("in_clique", False),
            sort_features=hp_dict.get("sort_features", True),
            num_layers=hp_dict.get("num_layers", 6),
            hidden_dim=hp_dict.get("hidden_dim", 20),
            mlp_activations=hp_dict.get("mlp_activations", nn.Tanh),
            init_std=float(hp_dict.get("init_std", 1.0)),
            block_wise_dropout=hp_dict.get("block_wise_dropout", True),
            mlp_dropout_prob=float(hp_dict.get("mlp_dropout_prob", 0.1)),
            sampling=hp_dict.get("sampling", "normal"),
            pre_sample_cause_stats=hp_dict.get("pre_sample_cause_stats", False),
            noise_std=float(hp_dict.get("noise_std", 0.01)),
            pre_sample_noise_std=hp_dict.get("pre_sample_noise_std", False),
            device=device,
        )
    if prior_type == "tree_scm":
        # TreeSCM internally forces is_causal=False and small layer/hidden sizes
        # for speed. Default to sklearn ExtraTrees so xgboost stays optional.
        return TreeSCM(
            seq_len=seq_len,
            num_features=num_features,
            num_causes=hp_dict.get("num_causes", 10),
            y_is_effect=hp_dict.get("y_is_effect", True),
            in_clique=hp_dict.get("in_clique", False),
            sort_features=hp_dict.get("sort_features", True),
            tree_model=hp_dict.get("tree_model", "extra_trees"),
            max_depth_lambda=float(hp_dict.get("max_depth_lambda", 0.5)),
            n_estimators_lambda=float(hp_dict.get("n_estimators_lambda", 0.5)),
            sampling=hp_dict.get("sampling", "normal"),
            pre_sample_cause_stats=hp_dict.get("pre_sample_cause_stats", False),
            noise_std=float(hp_dict.get("noise_std", 0.01)),
            pre_sample_noise_std=hp_dict.get("pre_sample_noise_std", False),
            device=device,
        )
    raise ValueError(f"Unknown prior_type {prior_type!r}")


def generate_scm_dataset(
    hp_dict: dict,
    seq_len: int,
    num_features: int,
    train_size: int,
    max_features: int,
    max_classes: int,
    device: str,
    task: str = "classification",
    allow_tree: bool = True,
    reparam: bool = False,
    mix_probas: tuple[float, float] = (0.7, 0.3),
    privileged: bool = False,
    mc_samples: int = 32,
) -> tuple[Tensor, Tensor, Tensor] | tuple[Tensor, Tensor, Tensor, Tensor]:
    """Generate one (X, y, d) dataset triple via an MLP/Tree SCM + Reg2Cls.

    Args:
        hp_dict: HP values sampled from LearnableHPPrior (Python scalars/objects).
        seq_len: Total sequence length (train + test rows).
        num_features: Number of active features for this dataset.
        train_size: Number of train rows.
        max_features: Padding target for X's last dimension.
        max_classes: Maximum number of target classes (classification only).
        device: Torch device string.
        task: Either "classification" (default) or "regression". When
            "regression", passes num_classes=0 to Reg2Cls which standard-scales
            y and skips class assignment, and the classification sanity check is
            skipped (continuous targets have no class-balance constraint).
        allow_tree: If True, datasets may be drawn from TreeSCM per mix_probas.
        reparam: If True, force MLPSCM (TreeSCM is non-differentiable). Phase B
            pathwise gradients require the MLP route.
        mix_probas: (p_mlp, p_tree) probabilities when tree is allowed.
        privileged: If True, also return f_signal, the standardized noiseless
            signal aligned with y. Forces MLP-SCM (Tree-SCM extraction is not
            implemented). Requires task="regression".
        mc_samples: Number of Monte-Carlo draws used to estimate f_signal when
            privileged=True.

    Returns:
        X: (seq_len, max_features) float tensor, zero-padded to max_features.
        y: (seq_len,) float tensor for regression, long tensor for classification.
        d: scalar long tensor — number of active (non-constant) features.

        When privileged=True, returns a 4-tuple (X, y, d, f_signal) where
        f_signal: (seq_len,) is the standardized noiseless signal aligned with y.
        Privileged mode forces MLP-SCM (Tree-SCM extraction is not implemented).
    """
    num_classes = 0 if task == "regression" else np.random.randint(2, max_classes + 1)
    params = {
        "seq_len": seq_len,
        "num_features": num_features,
        "max_features": max_features,
        "num_classes": num_classes,
        "train_size": train_size,
        "device": device,
        "multiclass_type": hp_dict.get("multiclass_type", "value"),
        # Reg2Cls fixed params (from DEFAULT_FIXED_HP)
        "balanced": False,
        "multiclass_ordered_prob": 0.0,
        "cat_prob": 0.2,
        "max_categories": float("inf"),
        "scale_by_max_features": False,
        "permute_features": True,
        "permute_labels": True,
    }

    if privileged:
        if task != "regression":
            raise ValueError("privileged=True requires task='regression'")
        for _ in range(10):
            with torch.no_grad(), joblib.parallel_config(backend="threading"):
                scm = _build_scm("mlp_scm", hp_dict, seq_len, num_features, device)
                X_raw, y_raw, f_raw = mlp_signal_labels(scm, M=mc_samples)
            # Standardize f with y's affine BEFORE Reg2Cls mutates y.
            f_std = standardize_like_y(f_raw, y_raw)
            X_out, y_out = Reg2Cls(params)(X_raw, y_raw)  # y_out standardized identically

            X_b = X_out.unsqueeze(0)
            y_b = y_out.unsqueeze(0)
            d_b = torch.tensor([num_features], device=device, dtype=torch.long)
            X_b, d_b = Prior.delete_unique_features(X_b, d_b)
            if (d_b > 0).all():
                return (
                    X_b.squeeze(0).float(),
                    y_b.squeeze(0).float(),
                    d_b.squeeze(0),
                    f_std.float(),
                )
        # Fallback: degenerate zero dataset with zero signal.
        return (
            torch.zeros(seq_len, max_features, device=device),
            torch.zeros(seq_len, dtype=torch.float32, device=device),
            torch.tensor(1, dtype=torch.long, device=device),
            torch.zeros(seq_len, dtype=torch.float32, device=device),
        )

    for _ in range(10):  # retry loop for sanity check
        prior_type = _sample_prior_type(allow_tree, reparam, mix_probas)
        # TreeSCM fits sklearn trees with MultiOutputRegressor(n_jobs=-1); the
        # loky backend spawns one process per output, which on Windows costs
        # seconds per tiny fit. Force the threading backend to keep it in-process.
        with torch.no_grad(), joblib.parallel_config(backend="threading"):
            scm = _build_scm(prior_type, hp_dict, seq_len, num_features, device)
            X_raw, y_raw = scm()
        X_raw, y_raw = Reg2Cls(params)(X_raw, y_raw)

        # Reg2Cls already pads X to (seq_len, max_features); add batch dim for Prior utilities
        X_b = X_raw.unsqueeze(0)  # (1, seq_len, max_features)
        y_b = y_raw.unsqueeze(0)  # (1, seq_len)
        d_b = torch.tensor([num_features], device=device, dtype=torch.long)

        X_b, d_b = Prior.delete_unique_features(X_b, d_b)
        sane = (d_b > 0).all() and (
            task == "regression" or Prior.sanity_check(X_b, y_b, train_size)
        )
        if sane:
            y_out = y_b.squeeze(0)
            y_out = y_out.float() if task == "regression" else y_out.long()
            return X_b.squeeze(0).float(), y_out, d_b.squeeze(0)

    # Fallback: return a zero dataset (sanity check failed all retries)
    X_fallback = torch.zeros(seq_len, max_features, device=device)
    y_fallback = torch.zeros(
        seq_len, dtype=torch.float32 if task == "regression" else torch.long, device=device
    )
    d_fallback = torch.tensor(1, dtype=torch.long, device=device)
    return X_fallback, y_fallback, d_fallback
