from dataclasses import dataclass

from torch import Tensor


@dataclass
class SyntheticBatch:
    """One batch of synthetic datasets from the prior.

    Shapes:
        X:           (B, T, H)  — full sequence (train + test rows)
        y:           (B, T)     — labels for all rows
        d:           (B,)       — number of active features per dataset
        seq_lens:    (B,)       — actual sequence length per dataset
        train_sizes: (B,)       — number of train rows per dataset
        y_oracle:    (B, T, M)  — optional oracle draws of y (synthetic prior only)
    """

    X: Tensor  # (B, T, H)
    y: Tensor  # (B, T)
    d: Tensor  # (B,)
    seq_lens: Tensor  # (B,)
    train_sizes: Tensor  # (B,)
    task: str = "classification"
    # Regression only: M oracle re-draws of every row's target, (B, T, M), in y's space.
    y_oracle: Tensor | None = None

    def split(self, i: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return (X_train, y_train, X_test, y_test) for dataset i.

        Args:
            i: Index of the dataset within the batch.

        Returns:
            Tuple of (X_train, y_train, X_test, y_test) where train rows are
            the first train_sizes[i] rows and test rows are the remainder.
        """
        n = int(self.train_sizes[i].item())
        X_tr = self.X[i, :n]
        y_tr = self.y[i, :n]
        X_te = self.X[i, n:]
        y_te = self.y[i, n:]
        return X_tr, y_tr, X_te, y_te
