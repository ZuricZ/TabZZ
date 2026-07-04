"""Turn a raw TabArena design matrix into the numeric tensors the model needs.

The in-context evaluation path can hand raw frames to TabICL's sklearn wrapper,
which preprocesses internally. The real-data finetuning path backpropagates
through :meth:`TabICLModel.forward_train`, so it needs numeric tensors up front.
This module supplies a leakage-safe preprocessing fit **on the training rows
only**: median/most-frequent imputation, ordinal encoding of categoricals,
standardization of numeric features, and standardization of the target.

The pipeline is intentionally plain sklearn (not TabICL's internal preprocessing)
so it is dependency-light and testable; it may differ slightly from the wrapper's
own preprocessing, which is acceptable for the finetuning path.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TargetStats:
    """Mean and std used to standardize (and invert) the target.

    Attributes:
        mean: Training-target mean.
        std: Training-target std (floored away from zero).
    """

    mean: float
    std: float

    def invert(self, y_std: np.ndarray) -> np.ndarray:
        """Map standardized targets back to the original scale.

        Args:
            y_std: Standardized targets.

        Returns:
            Targets on the original scale.
        """
        return y_std * self.std + self.mean


def preprocess_split(
    X: np.ndarray,
    y: np.ndarray,
    categorical_mask: np.ndarray,
    train_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, TargetStats]:
    """Fit preprocessing on train rows, transform all rows.

    Numeric columns are median-imputed and standardized; categorical columns are
    most-frequent-imputed and ordinal-encoded (unknown categories map to -1). The
    target is standardized by the training mean/std. All statistics are computed
    on ``train_idx`` only, so no test information leaks.

    Args:
        X: Raw feature matrix (n_rows, n_features); numeric or object columns.
        y: Raw continuous target (n_rows,).
        categorical_mask: Boolean mask (n_features,); True marks a categorical.
        train_idx: Row indices to fit statistics on.

    Returns:
        Tuple ``(X_num, y_std, stats)`` where ``X_num`` is float32
        (n_rows, n_features), ``y_std`` is float32 (n_rows,), and ``stats``
        carries the target mean/std.
    """
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import OrdinalEncoder, StandardScaler

    n_rows, n_features = X.shape
    cat_mask = np.asarray(categorical_mask, dtype=bool)
    X_num = np.zeros((n_rows, n_features), dtype=np.float64)
    Xtr = X[train_idx]

    for j in range(n_features):
        col = X[:, j : j + 1]
        col_tr = Xtr[:, j : j + 1]
        if cat_mask[j]:
            imp = SimpleImputer(strategy="most_frequent")
            enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            imp.fit(col_tr.astype(object))
            enc.fit(imp.transform(col_tr.astype(object)))
            X_num[:, j : j + 1] = enc.transform(imp.transform(col.astype(object)))
        else:
            col_f = col.astype(np.float64)
            col_tr_f = col_tr.astype(np.float64)
            imp = SimpleImputer(strategy="median")
            scl = StandardScaler()
            imp.fit(col_tr_f)
            scl.fit(imp.transform(col_tr_f))
            X_num[:, j : j + 1] = scl.transform(imp.transform(col_f))

    y = np.asarray(y, dtype=np.float64)
    mean = float(y[train_idx].mean())
    std = max(float(y[train_idx].std()), 1e-6)
    y_std = (y - mean) / std
    return X_num.astype(np.float32), y_std.astype(np.float32), TargetStats(mean, std)
