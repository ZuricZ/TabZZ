"""Pack a real (X, y) split into the :class:`SyntheticBatch` the harness speaks.

Every downstream scorer — :class:`RealTabICLRegressor`, :class:`RegretBaseline`,
:class:`TabICLModel.forward_train` — already consumes a :class:`SyntheticBatch`.
Reshaping a real dataset split into that format therefore reuses the entire
scoring path with no special-casing for real vs synthetic data.
"""

import numpy as np
import torch

from tabzz.interfaces.dataset import SyntheticBatch


def batch_from_split(
    X_num: np.ndarray,
    y_std: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    device: str = "cpu",
) -> SyntheticBatch:
    """Build a single-dataset regression batch (B=1) with train rows first.

    The train rows are laid out before the test rows, and ``train_sizes`` marks
    the boundary, so the batch obeys the ``train_sizes.min()`` split invariant.

    Args:
        X_num: Numeric feature matrix (n_rows, n_features), float.
        y_std: Standardized continuous target (n_rows,).
        train_idx: Row indices used as the in-context training rows.
        test_idx: Row indices used as the test rows (disjoint from train).
        device: Torch device string.

    Returns:
        A :class:`SyntheticBatch` with ``task="regression"`` and B=1.
    """
    train_idx = np.asarray(train_idx, dtype=int)
    test_idx = np.asarray(test_idx, dtype=int)
    order = np.concatenate([train_idx, test_idx])
    X = torch.as_tensor(X_num[order], dtype=torch.float32, device=device).unsqueeze(0)
    y = torch.as_tensor(y_std[order], dtype=torch.float32, device=device).unsqueeze(0)
    n_features = X_num.shape[1]
    seq_len = len(order)
    return SyntheticBatch(
        X=X,
        y=y,
        d=torch.tensor([n_features], dtype=torch.long, device=device),
        seq_lens=torch.tensor([seq_len], dtype=torch.long, device=device),
        train_sizes=torch.tensor([len(train_idx)], dtype=torch.long, device=device),
        task="regression",
    )
