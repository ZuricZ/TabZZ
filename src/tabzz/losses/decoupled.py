import torch
from torch import Tensor

from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.interfaces.loss import Loss
from tabzz.losses.crps import crps_from_quantiles
from tabzz.losses.quantile_ops import sample_from_quantiles, energy_crps


def split_decoupled(prediction: Tensor, num_quantiles: int) -> tuple[Tensor, Tensor]:
    """Split a DecoupledHead output into (signal_q, noise_q).

    Args:
        prediction: Tensor of shape (..., 2*num_quantiles) from DecoupledHead.
        num_quantiles: Number of quantile levels per head.

    Returns:
        (signal_q, noise_q), each (..., num_quantiles).
    """
    return prediction[..., :num_quantiles], prediction[..., num_quantiles:]


class DecoupledLoss(Loss):
    """Three-term decoupled CRPS loss (per-dataset, unreduced).

    L = CRPS(q^y, y) + λ_f·CRPS(Q^f, f_τ) + λ_ν·CRPS(Q^ν, ε*), where:
      - Q^f, Q^ν are the signal/noise quantile heads (split from `prediction`);
      - f_τ = batch.f_signal (privileged noiseless signal); ε* = y − f_τ;
      - q^y = Q^f ∗ Q^ν is the convolution, scored by an energy-form CRPS on
        sample-space draws y⁽ˢ⁾ = Q^f(U) + Q^ν(V).

    Returns (B,) — reduction is the caller's job. Requires privileged batches
    (batch.f_signal not None).

    Args:
        num_quantiles: Quantile levels per head (matches the model). Must be odd.
        lambda_f: Weight on the signal-supervision term (paper default 1.0).
        lambda_nu: Weight on the noise-supervision term (paper default 0.1).
        num_conv_samples: Sample count S for the convolution's energy CRPS.
    """

    is_strictly_proper = True

    def __init__(
        self,
        num_quantiles: int = 999,
        lambda_f: float = 1.0,
        lambda_nu: float = 0.1,
        num_conv_samples: int = 64,
    ) -> None:
        self.num_quantiles = num_quantiles
        self.lambda_f = lambda_f
        self.lambda_nu = lambda_nu
        self.num_conv_samples = num_conv_samples
        self.tau = torch.linspace(0.0, 1.0, num_quantiles + 2)[1:-1]  # (m,)

    def components(self, prediction: Tensor, batch: SyntheticBatch) -> dict[str, Tensor]:
        """Return the three per-dataset CRPS channels, each (B,), unweighted.

        Args:
            prediction: DecoupledHead output (B, test_size, 2*num_quantiles).
            batch: SyntheticBatch with continuous `y` and privileged `f_signal`.

        Returns:
            Dict with keys "obs", "signal", "noise", each a (B,) tensor — the
            observation-fit, signal-supervision, and noise-supervision CRPS
            terms before the λ weights. Useful for per-channel diagnostics.

        Raises:
            ValueError: If batch.f_signal is None.
        """
        if batch.f_signal is None:
            raise ValueError(
                "DecoupledLoss requires batch.f_signal (privileged signal labels). "
                "Use a PriorConfig(privileged=True) generator."
            )
        device = prediction.device
        signal_q, noise_q = split_decoupled(prediction, self.num_quantiles)  # (B,test,m) each
        B, test_size, _ = signal_q.shape
        train_size = int(batch.train_sizes.min().item())
        sl = slice(train_size, train_size + test_size)
        y_test = batch.y[:, sl].to(device)                 # (B, test)
        f_test = batch.f_signal[:, sl].to(device)          # (B, test)
        eps_test = y_test - f_test                         # (B, test)
        tau = self.tau.to(device)

        signal_crps = crps_from_quantiles(signal_q, f_test, tau).mean(dim=1)   # (B,)
        noise_crps = crps_from_quantiles(noise_q, eps_test, tau).mean(dim=1)   # (B,)

        S = self.num_conv_samples
        u = torch.rand(B, test_size, S, device=device)
        v = torch.rand(B, test_size, S, device=device)
        f_s = sample_from_quantiles(signal_q, tau, u)      # (B, test, S)
        eps_s = sample_from_quantiles(noise_q, tau, v)     # (B, test, S)
        y_s = f_s + eps_s                                  # (B, test, S)
        obs_crps = energy_crps(y_s, y_test).mean(dim=1)    # (B,)

        return {"obs": obs_crps, "signal": signal_crps, "noise": noise_crps}

    def __call__(self, prediction: Tensor, batch: SyntheticBatch) -> Tensor:
        """Compute the 3-term decoupled CRPS per dataset.

        Args:
            prediction: DecoupledHead output (B, test_size, 2*num_quantiles).
            batch: SyntheticBatch with continuous `y` and privileged `f_signal`.

        Returns:
            Per-dataset loss of shape (B,). No reduction across datasets.

        Raises:
            ValueError: If batch.f_signal is None.
        """
        c = self.components(prediction, batch)
        return c["obs"] + self.lambda_f * c["signal"] + self.lambda_nu * c["noise"]
