import math

import torch.nn as nn
from torch import Tensor


class LoRALinear(nn.Module):
    """Low-rank adaptation wrapper around a frozen nn.Linear (Hu et al. 2022).

    Adds a trainable low-rank path B(A(x)) * (alpha/rank) to a frozen base
    linear layer. The base weight is frozen in __init__; only A and B train.

    Args:
        base: The nn.Linear to wrap. Its weight is frozen in-place.
        rank: LoRA rank r. Must be > 0.
        alpha: LoRA scaling factor. The effective scale is alpha/rank.
    """

    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        self.base = base
        self.rank = rank
        self.scale = alpha / rank
        in_dim, out_dim = base.in_features, base.out_features
        self.A = nn.Linear(in_dim, rank, bias=False)
        self.B = nn.Linear(rank, out_dim, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)
        for p in base.parameters():
            p.requires_grad = False

    @property
    def weight(self) -> Tensor:
        """Proxy to the base layer's weight for callers that access it directly."""
        return self.base.weight

    @property
    def bias(self) -> Tensor | None:
        """Proxy to the base layer's bias for callers that access it directly."""
        return self.base.bias

    def forward(self, x: Tensor) -> Tensor:
        """Compute base(x) + scale * B(A(x)).

        Args:
            x: Input tensor of shape (..., in_features).

        Returns:
            base(x) + scale * B(A(x)), shape (..., out_features).
        """
        return self.base(x) + self.scale * self.B(self.A(x))


def apply_lora(
    module: nn.Module,
    rank: int,
    alpha: float,
    target_stages: list[str],
) -> None:
    """Apply LoRA in-place to a TabICL module's ICL attention + head layers.

    Replaces targeted nn.Linear layers with LoRALinear wrappers. Freezes
    col_embedder and row_interactor entirely (requires_grad=False on all params).

    Args:
        module: The TabICL nn.Module (accessed via TabICLModel.module).
        rank: LoRA rank. If 0, this function is a no-op.
        alpha: LoRA scaling factor.
        target_stages: List of stage names to apply LoRA to.
            "icl" applies to ICL attention out_proj + feedforward.
            "head" applies to the monotone head (regression only).
    """
    if rank == 0:
        return

    # Freeze embedder + row-interaction
    for sub in (module.col_embedder, module.row_interactor):
        for p in sub.parameters():
            p.requires_grad = False

    if "icl" in target_stages:
        for block in module.icl_predictor.tf_icl.blocks:
            block.attn.out_proj = LoRALinear(block.attn.out_proj, rank, alpha)
            block.linear1 = LoRALinear(block.linear1, rank, alpha)
            block.linear2 = LoRALinear(block.linear2, rank, alpha)

    if "head" in target_stages:
        decoder = module.icl_predictor.decoder
        if hasattr(decoder, "trunk"):  # MonotoneQuantileHead
            decoder.trunk[0] = LoRALinear(decoder.trunk[0], rank, alpha)
            decoder.proj = LoRALinear(decoder.proj, rank, alpha)
