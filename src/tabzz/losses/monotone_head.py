import torch
from torch import Tensor, nn


class MonotoneQuantileHead(nn.Module):
    """Median-anchored, structurally non-crossing quantile head (paper §8).

    Predicts the median quantile (τ = ½, exact since num_quantiles is odd) plus
    non-negative softplus increments accumulated *outward* from the median —
    subtracted below, added above — so the output is non-decreasing along the
    quantile axis by construction (crossing rate ≡ 0). Accumulation depth is
    halved vs. cumulating from the bottom. Drop-in replacement for TabICL's
    independent-quantile `ICLearning.decoder`.

    Args:
        d_model: Input feature dimension of the ICL representation.
        num_quantiles: Number of quantile levels. Must be odd so the median is
            an exact level.
        hidden_mult: Width multiplier of the trunk hidden layer.

    Raises:
        ValueError: If num_quantiles is even.
    """

    def __init__(
        self,
        d_model: int,
        num_quantiles: int = 999,
        hidden_mult: int = 2,
        init_increment_bias: float = -5.0,
    ) -> None:
        super().__init__()
        if num_quantiles % 2 == 0:
            raise ValueError(f"num_quantiles must be odd, got {num_quantiles}")
        self.num_quantiles = num_quantiles
        self.half = (num_quantiles - 1) // 2
        self.trunk = nn.Sequential(
            nn.Linear(d_model, d_model * hidden_mult),
            nn.GELU(),
        )
        # outputs: 1 median + `half` below-increments + `half` above-increments
        self.proj = nn.Linear(d_model * hidden_mult, 1 + 2 * self.half)
        # Initialize the increment logits with a negative bias so each softplus
        # increment is tiny at init. Otherwise softplus(0)≈0.69 accumulated over
        # `half` (≈499) steps gives an initial predictive spread of ~700 — wildly
        # overdispersed vs standardized (~N(0,1)) targets, making initial CRPS ~57
        # and identical across datasets (no differential regret for the tilt to
        # exploit). softplus(-5)≈0.0067 → one-sided spread ≈ half·0.0067 ≈ 3.3,
        # i.e. total spread ≈ 6.6, matching N(0,1) tails.
        with torch.no_grad():
            self.proj.bias[0].zero_()                       # median starts at 0
            self.proj.bias[1:].fill_(init_increment_bias)   # increments start tiny
        self.last_median: Tensor | None = None  # set in forward, for tests/inspection

    def forward(self, src: Tensor) -> Tensor:
        """Map ICL representations to monotone quantiles.

        Args:
            src: Representation of shape (..., d_model).

        Returns:
            Quantiles of shape (..., num_quantiles), non-decreasing along the
            last axis.
        """
        raw = self.proj(self.trunk(src))                       # (..., 1 + 2*half)
        median = raw[..., :1]                                  # (..., 1)
        below = nn.functional.softplus(raw[..., 1 : 1 + self.half])   # (..., half)
        above = nn.functional.softplus(raw[..., 1 + self.half :])     # (..., half)

        down = median - torch.cumsum(below, dim=-1)            # (..., half), below median
        up = median + torch.cumsum(above, dim=-1)              # (..., half), above median
        down_asc = torch.flip(down, dims=[-1])                 # ascending toward median

        self.last_median = median
        return torch.cat([down_asc, median, up], dim=-1)       # (..., num_quantiles)
