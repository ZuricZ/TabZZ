import numpy as np
import torch
from sklearn.ensemble import RandomForestRegressor
from torch import Tensor

from tabzz.interfaces.dataset import SyntheticBatch


def signal_informativeness(
    batch: SyntheticBatch, n_estimators: int = 50, seed: int = 0
) -> Tensor:
    """Per-dataset signal R²: how learnable the privileged f_τ is from X.

    A logged diagnostic (NOT a gate). Estimates I(D) = Var_x(E[f|x]) / Var_x(f)
    as the held-out R² of a RandomForest fit on (X_train, f_train) and scored on
    (X_test, f_test). Low I(D) on a dataset the tilt up-weights flags the
    causal-bias parking failure mode (signal present but not learnable from x).

    Args:
        batch: SyntheticBatch with privileged `f_signal`.
        n_estimators: Trees in the RandomForest.
        seed: RandomForest seed.

    Returns:
        Per-dataset R² of shape (B,); NaN where undefined (degenerate split).

    Raises:
        ValueError: If batch.f_signal is None.
    """
    if batch.f_signal is None:
        raise ValueError("signal_informativeness requires batch.f_signal")
    B = batch.X.shape[0]
    train_size = int(batch.train_sizes.min().item())
    out = torch.full((B,), float("nan"))
    for i in range(B):
        d = max(int(batch.d[i].item()), 1)
        X = batch.X[i, :, :d].detach().cpu().numpy()
        f = batch.f_signal[i].detach().cpu().numpy()
        X_tr, f_tr = X[:train_size], f[:train_size]
        X_te, f_te = X[train_size:], f[train_size:]
        if len(f_tr) < 2 or len(f_te) < 1 or float(np.std(f_te)) < 1e-8:
            continue
        rf = RandomForestRegressor(n_estimators=n_estimators, random_state=seed)
        rf.fit(X_tr, f_tr)
        pred = rf.predict(X_te)
        ss_res = float(((f_te - pred) ** 2).sum())
        ss_tot = float(((f_te - f_te.mean()) ** 2).sum())
        out[i] = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else float("nan")
    return out
