import torch.nn.functional as F
from torch import Tensor

from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.interfaces.loss import Loss


class NLLLoss(Loss):
    """Per-dataset mean cross-entropy over test rows (unreduced).

    Returns mean NLL per dataset, shape (B,). No reduction to scalar —
    the training loop aggregates (with or without IS weights).

    Shapes:
        logits:  (B, test_size, C)
        returns: (B,)  — mean CE per dataset
    """

    is_strictly_proper: bool = True

    def __call__(self, logits: Tensor, batch: SyntheticBatch) -> Tensor:
        """Compute per-dataset mean cross-entropy over test rows.

        Args:
            logits: Model output logits of shape (B, test_size, num_classes).
            batch: The SyntheticBatch whose test labels are the targets.

        Returns:
            Per-dataset mean NLL losses of shape (B,). No reduction is
            applied — the caller is responsible for weighting and aggregation.
        """
        B, test_size, C = logits.shape
        train_size = int(batch.train_sizes.min().item())
        y_test = batch.y[:, train_size : train_size + test_size]  # (B, test_size)
        per_token_loss = F.cross_entropy(
            logits.reshape(B * test_size, C),
            y_test.reshape(B * test_size).to(logits.device),
            reduction="none",
        )  # (B * test_size,)
        return per_token_loss.reshape(B, test_size).mean(dim=1)  # (B,)
