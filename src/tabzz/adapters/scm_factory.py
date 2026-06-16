import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

# vendored TabICL imports — only adapters/ may import from third_party
from tabicl.prior._mlp_scm import MLPSCM
from tabicl.prior._reg2cls import Reg2Cls
from tabicl.prior._dataset import Prior


def generate_scm_dataset(
    hp_dict: dict,
    seq_len: int,
    num_features: int,
    train_size: int,
    max_features: int,
    max_classes: int,
    device: str,
    task: str = "classification",
) -> tuple[Tensor, Tensor, Tensor]:
    """Generate one (X, y, d) dataset triple via MLPSCM + Reg2Cls.

    Args:
        hp_dict: HP values sampled from LearnableHPPrior (Python scalars/objects).
        seq_len: Total sequence length (train + test rows).
        num_features: Number of active features for this dataset.
        train_size: Number of train rows.
        max_features: Padding target for X's last dimension.
        max_classes: Maximum number of target classes.
        device: Torch device string.
        task: Either "classification" (default) or "regression". When
            "regression", passes num_classes=0 to Reg2Cls which standard-scales
            y and skips class assignment.

    Returns:
        X: (seq_len, max_features) float tensor, zero-padded to max_features.
        y: (seq_len,) float tensor for regression, long tensor for classification.
        d: scalar long tensor — number of active (non-constant) features.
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

    for _ in range(10):  # retry loop for sanity check
        with torch.no_grad():
            scm = MLPSCM(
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
            X_raw, y_raw = scm()
        X_raw, y_raw = Reg2Cls(params)(X_raw, y_raw)

        # Reg2Cls already pads X to (seq_len, max_features); add batch dim for Prior utilities
        X_b = X_raw.unsqueeze(0)   # (1, seq_len, max_features)
        y_b = y_raw.unsqueeze(0)   # (1, seq_len)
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
