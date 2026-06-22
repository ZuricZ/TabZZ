import torch
from torch import Tensor

from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.interfaces.loss import Loss
from tabzz.losses.crps import crps_from_quantiles
from tabzz.losses.decoupled import split_decoupled


class SignalCRPS(Loss):
    """CRPS of the decoupled model's signal head Q^f against the privileged f_τ.

    This is the D1 *tilt* loss for decoupled ICL: paired with `SignalRegretBaseline`
    (floor 0), `TiltedPrior`'s excess `ℓ_θ − ℓ★` equals the signal regret
    CRPS(Q^f, f_τ). Consumes the decoupled `(B, test, 2*num_quantiles)` output and
    scores only the signal half (the noise half is ignored here). Returns (B,)
    unreduced. Strictly proper (CRPS), so it satisfies the D1×D2 composition guard.

    Args:
        num_quantiles: Quantile levels per head (matches the model). Must be odd.
    """

    is_strictly_proper = True

    def __init__(self, num_quantiles: int = 999) -> None:
        self.num_quantiles = num_quantiles
        self.tau = torch.linspace(0.0, 1.0, num_quantiles + 2)[1:-1]  # (m,)

    def __call__(self, prediction: Tensor, batch: SyntheticBatch) -> Tensor:
        """Score the signal head against f_τ over the test rows.

        Args:
            prediction: Decoupled output (B, test_size, 2*num_quantiles).
            batch: SyntheticBatch with privileged `f_signal`.

        Returns:
            Per-dataset signal CRPS of shape (B,).

        Raises:
            ValueError: If batch.f_signal is None.
        """
        if batch.f_signal is None:
            raise ValueError(
                "SignalCRPS requires batch.f_signal (privileged signal labels). "
                "Use a PriorConfig(privileged=True) generator."
            )
        signal_q, _ = split_decoupled(prediction, self.num_quantiles)  # (B, test, m)
        _, test_size, _ = signal_q.shape
        train_size = int(batch.train_sizes.min().item())
        sl = slice(train_size, train_size + test_size)
        f_test = batch.f_signal[:, sl].to(prediction.device)          # (B, test)
        tau = self.tau.to(prediction.device)
        return crps_from_quantiles(signal_q, f_test, tau).mean(dim=1)  # (B,)
