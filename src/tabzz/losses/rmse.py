"""RMSE point-prediction metric for the regret reward (heuristic variant).

This is a *metric*, not a training loss: the model is still trained on CRPS. It
scores the model's point prediction (the mean of its predicted quantiles) by
RMSE, so a regret can be formed against a GBDT reference fit with an MSE loss.

RMSE is a consistent scoring function for the mean, not a strictly proper scoring
rule for the full predictive law, so the exact D1×D2 anti-collapse theorem does
not apply — this is the cheap, benchmark-aligned heuristic reward (the GBDT
reference collapses from a 999-quantile fit to a single MSE regression). The
noise floor still cancels in expectation, since both the model's mean and the
reference's mean approach the conditional mean on unlearnable data.

The point prediction is the mean of the predicted quantiles (≈ the distribution
mean), to match the MSE reference (which predicts the mean) — not the median.
"""

from torch import Tensor

from tabzz.interfaces.dataset import SyntheticBatch


class RMSEMetric:
    """Per-dataset RMSE of the model's mean prediction (unreduced over datasets).

    Consumes the head's quantiles ``(B, test_size, m)`` and continuous test
    targets; returns per-dataset RMSE of shape ``(B,)``. Same call signature as a
    :class:`Loss` so it can stand in as the round scheme's regret metric, but it
    is a metric (no gradient use) — the training loss stays CRPS.

    Args:
        num_quantiles: Number of quantile levels (kept for interface parity).
    """

    is_strictly_proper = False

    def __init__(self, num_quantiles: int = 999) -> None:
        self.num_quantiles = num_quantiles

    def __call__(self, prediction: Tensor, batch: SyntheticBatch) -> Tensor:
        """Per-dataset RMSE of the mean-of-quantiles point prediction.

        Args:
            prediction: Quantiles of shape (B, test_size, m).
            batch: SyntheticBatch with continuous test targets in ``y``.

        Returns:
            Per-dataset RMSE, shape (B,). No reduction across datasets.
        """
        _, test_size, _ = prediction.shape
        train_size = int(batch.train_sizes.min().item())
        y_test = batch.y[:, train_size : train_size + test_size].to(prediction.device)
        point = prediction.mean(dim=-1)  # (B, test_size) — distribution mean
        return (point - y_test).pow(2).mean(dim=1).sqrt()  # (B,)
