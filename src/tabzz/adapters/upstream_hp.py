"""Upstream TabICL hyperparameter sampling for the regression prior (audit F6).

TabICLPrior's regression path used ``hp_dict={}``, i.e. every dataset from one
fixed SCM (init_std=1, noise_std=0.01, 6 layers, hidden 20, Tanh). This mirrors
upstream ``PriorDataset.get_batch``: one meta-draw per group of
``group_size`` datasets, then per-dataset draws from the returned sub-samplers.
"""

import importlib.util
import warnings

import torch

# vendored TabICL import — only adapters/ may import from third_party
from tabicl.prior._hp_sampling import HpSamplerList
from tabicl.prior._prior_config import DEFAULT_FIXED_HP, DEFAULT_SAMPLED_HP

_HAS_XGBOOST = importlib.util.find_spec("xgboost") is not None
_warned = False


def _tree_model() -> str:
    global _warned
    if _HAS_XGBOOST:
        return "xgboost"
    if not _warned:
        warnings.warn(
            "xgboost not installed; TreeSCM falls back to extra_trees (upstream uses xgboost)",
            stacklevel=2,
        )
        _warned = True
    return "extra_trees"


def _scalar(v):
    if isinstance(v, torch.Tensor) and v.numel() == 1:
        return v.item()
    return v


def sample_upstream_hp_dicts(n: int, group_size: int, device: str = "cpu") -> list[dict]:
    """Draw ``n`` per-dataset HP dicts the way upstream PriorDataset does.

    Args:
        n: Number of datasets.
        group_size: Datasets sharing one meta-draw (upstream ``batch_size_per_gp``).
        device: Device for the samplers.

    Returns:
        List of HP dicts ready for ``generate_scm_dataset(hp_dict=...)``.
    """
    out: list[dict] = []
    tree_model = _tree_model()
    while len(out) < n:
        group = HpSamplerList(DEFAULT_SAMPLED_HP, device=device).sample()
        for _ in range(min(group_size, n - len(out))):
            hp = {k: _scalar(v() if callable(v) else v) for k, v in group.items()}
            hp["tree_model"] = tree_model
            hp["max_depth_lambda"] = DEFAULT_FIXED_HP["tree_depth_lambda"]
            hp["n_estimators_lambda"] = DEFAULT_FIXED_HP["tree_n_estimators_lambda"]
            out.append(hp)
    return out
