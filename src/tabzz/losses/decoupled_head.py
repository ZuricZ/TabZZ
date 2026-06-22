import torch
from torch import Tensor, nn

from tabzz.losses.monotone_head import MonotoneQuantileHead


class DecoupledHead(nn.Module):
    """Two monotone quantile heads: a per-query signal head and a per-dataset noise head.

    Drop-in replacement for TabICL's `ICLearning.decoder`. Given the ICL
    representation `src` of shape (B, T, d_model), returns the concatenation
    (B, T, 2·num_quantiles) of:
      - `Q^f`: the per-query signal predictive (first `num_quantiles` columns);
      - `Q^ν`: the per-dataset noise predictive (last `num_quantiles` columns),
        computed from the mean-pooled representation and broadcast across rows.

    The concatenated tensor keeps dim-1 as rows so TabICL's downstream
    `out[:, train_size:]` slice works unchanged. The caller splits the last dim
    via `split_decoupled`.

    Args:
        d_model: Input feature dimension of the ICL representation.
        num_quantiles: Number of quantile levels per head. Must be odd.
    """

    def __init__(self, d_model: int, num_quantiles: int) -> None:
        super().__init__()
        self.num_quantiles = num_quantiles
        self.signal_head = MonotoneQuantileHead(d_model, num_quantiles)
        self.noise_head = MonotoneQuantileHead(d_model, num_quantiles)

    def forward(self, src: Tensor) -> Tensor:
        """Map ICL representations to concatenated signal+noise quantiles.

        Args:
            src: Representation of shape (B, T, d_model).

        Returns:
            Tensor of shape (B, T, 2·num_quantiles): signal quantiles followed by
            the per-dataset noise quantiles broadcast across the T rows.
        """
        signal_q = self.signal_head(src)                       # (B, T, m)
        # Pool over all rows (train+test) for the per-dataset noise law. This is
        # leakage-free: it pools the representation, not labels, and the test
        # inputs x are not privileged. Training-only head, so test-row presence
        # at inference is moot. Do not "fix" this to train-rows-only.
        pooled = src.mean(dim=1, keepdim=True)                 # (B, 1, d_model)
        noise_q = self.noise_head(pooled)                      # (B, 1, m)
        noise_q = noise_q.expand(-1, src.shape[1], -1)         # (B, T, m)
        return torch.cat([signal_q, noise_q], dim=-1)          # (B, T, 2m)
