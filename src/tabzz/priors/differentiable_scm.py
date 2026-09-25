import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

# Deliberate import from third_party inside priors/: differentiable_scm.py owns the
# reparam gradient path (Phase B), which requires direct subclassing of MLPSCM.
# scm_factory.py owns the standard Phase A path. Both are adapter-boundary exceptions
# with explanatory comments; no other priors/ files import from tabicl.
from tabicl.prior._mlp_scm import MLPSCM
from torch import Tensor

from tabzz.adapters.scm_factory import restandardize_by_train


class DifferentiableGaussianNoise(nn.Module):
    """Gaussian noise with reparameterisable noise_std for Phase B.

    Replaces GaussianNoise (which stores std as a Python float) so that
    noise_std_tensor can carry grad from phi through to the output.
    """

    def __init__(self, noise_std: Tensor) -> None:
        """Args:
        noise_std: Scalar tensor; carries grad from phi when reparam=True.
        """
        super().__init__()
        self.noise_std = noise_std

    def forward(self, X: Tensor) -> Tensor:
        """Args:
            X: Input tensor of any shape.

        Returns:
            X + noise_std * randn_like(X).
        """
        return X + self.noise_std.to(X.device) * torch.randn_like(X)


class DifferentiableMLPSCM(MLPSCM):
    """MLPSCM with reparameterised weight initialisation for Phase B.

    Stores frozen eps_W (N(0,1)) and mask_W buffers. In forward(), reconstructs
    W = init_std_tensor * mask_W * eps_W, enabling grad to flow from the loss
    through W back to init_std_tensor (and thus phi).

    Only instantiated when LearnableHPPrior.reparam=True.
    """

    def __init__(
        self,
        init_std_tensor: Tensor,
        noise_std_tensor: Tensor,
        **kwargs,
    ) -> None:
        """Args:
        init_std_tensor: Scalar tensor carrying grad from phi (init_std HP).
        noise_std_tensor: Scalar tensor carrying grad from phi (noise_std HP).
        **kwargs: Passed to MLPSCM.__init__ (seq_len, num_features, etc.).
                  init_std kwarg is overridden to 1.0 (scale applied in forward).
        """
        self._init_std_tensor = init_std_tensor
        self._noise_std_tensor = noise_std_tensor
        # Pass init_std=1.0 and noise_std=1.0 so parent stores weights of unit scale;
        # the actual scale is applied in forward() via init_std_tensor.
        kwargs["init_std"] = 1.0
        kwargs["noise_std"] = 1.0
        super().__init__(**kwargs)

    def initialize_parameters(self) -> None:
        """Stores frozen eps_W and mask_W buffers; zeros out actual weight data.

        For each weight matrix in self.layers, registers:
          - ``eps_<i>``: N(0,1) noise frozen at init.
          - ``mask_<i>``: binary mask matching the dropout pattern used at init.

        The actual parameter data is zeroed so the parent forward is not used.
        Bias parameters are left initialised by the default nn.Linear reset.
        """
        buf_index = 0
        for _, param in self.layers.named_parameters():
            if param.dim() != 2:
                # Bias: leave as-is, no reparam needed.
                continue

            eps = torch.randn_like(param.data)

            if self.block_wise_dropout:
                mask = torch.zeros_like(param.data)
                n_blocks = random.randint(1, math.ceil(math.sqrt(min(param.shape))))
                block_size = [dim // n_blocks for dim in param.shape]
                keep_prob = (n_blocks * block_size[0] * block_size[1]) / param.numel()
                scale = 1.0 / (keep_prob**0.5 if self.scale_init_std_by_dropout else 1.0)
                for block in range(n_blocks):
                    block_slice = tuple(slice(dim * block, dim * (block + 1)) for dim in block_size)
                    mask[block_slice] = scale
                # eps is already N(0,1); mask encodes both sparsity and scale.
            else:
                dropout_prob = min(self.mlp_dropout_prob, 0.99) if buf_index > 0 else 0.0
                keep = torch.bernoulli(torch.full_like(param.data, 1.0 - dropout_prob))
                std_scale = 1.0 / (
                    (1.0 - dropout_prob) ** 0.5 if self.scale_init_std_by_dropout else 1.0
                )
                mask = keep * std_scale

            self.register_buffer(f"_eps_W_{buf_index}", eps)
            self.register_buffer(f"_mask_W_{buf_index}", mask)

            # Zero out the actual weight so parent forward (if ever called) gives zeros.
            param.data.zero_()
            buf_index += 1

        self._num_weight_buffers = buf_index

    def forward(self) -> tuple[Tensor, Tensor]:
        """Generates synthetic data using reparameterised weights.

        Reconstructs W = init_std_tensor * mask_W * eps_W for each weight matrix,
        enabling grad to flow back to init_std_tensor.

        Returns:
            Tuple of (X, y) tensors as produced by the standard MLPSCM forward.
        """
        causes = self.xsampler.sample()  # (seq_len, num_causes)

        buf_index = 0

        def apply_linear_reparam(linear: nn.Linear, x: Tensor) -> Tensor:
            """Applies linear with reparameterised W."""
            nonlocal buf_index
            eps = getattr(self, f"_eps_W_{buf_index}")
            mask = getattr(self, f"_mask_W_{buf_index}")
            W = self._init_std_tensor * mask * eps
            buf_index += 1
            return F.linear(x, W, linear.bias)

        # Layer 0: plain nn.Linear (no activation, no noise).
        first_linear = self.layers[0]
        outputs = [causes, apply_linear_reparam(first_linear, causes)]

        # Layers 1+: nn.Sequential(activation, nn.Linear, GaussianNoise).
        for layer_seq in list(self.layers)[1:]:
            x = outputs[-1]
            activation, linear, _noise = layer_seq[0], layer_seq[1], layer_seq[2]
            x = activation(x)
            x = apply_linear_reparam(linear, x)
            # Replace frozen GaussianNoise with differentiable version.
            x = x + self._noise_std_tensor.to(x.device) * torch.randn_like(x)
            outputs.append(x)

        # outputs[0] = causes (raw), outputs[1] = first linear output (no activation).
        # Parent handle_outputs expects outputs[2:] as the "activated" layer outputs.
        activated_outputs = outputs[2:]

        X, y = self.handle_outputs(causes, activated_outputs)

        if torch.any(torch.isnan(X)) or torch.any(torch.isnan(y)):
            # TODO(reparam): zeros_like detaches X from the graph, so exploded
            # (NaN) draws — ~1/4 of samples at the current init_std range —
            # silently contribute ZERO phi-gradient. When Phase B is wired, either
            # narrow the init_std upper bound or reject grad-preservingly so the
            # loss lost to detachment is visible. See plan silly-wishing-wind.md.
            X = torch.zeros_like(X)
            y = torch.full_like(y, -100.0)

        if self.num_outputs == 1:
            y = y.squeeze(-1)

        return X, y


def _diff_standardize_pad(X: Tensor, y: Tensor, max_features: int) -> tuple[Tensor, Tensor]:
    """Grad-preserving feature/target standardization + feature padding.

    Replaces Reg2Cls's feature processing for the reparam path: Reg2Cls computes
    std via torch_nanstd, which calls ``.cpu().numpy()`` and both severs the
    autograd graph and errors on grad tensors. DifferentiableMLPSCM already
    replaces NaNs, so plain torch std (no NaN handling) is sufficient here.

    Args:
        X: (seq_len, num_features) grad-carrying features.
        y: (seq_len,) grad-carrying continuous targets.
        max_features: Padding target for X's last dim.

    Returns:
        X: (seq_len, max_features) standardized, clipped, zero-padded features.
        y: (seq_len,) standardized targets.
    """
    x_mean = X.mean(dim=0, keepdim=True)
    x_std = X.std(dim=0, unbiased=True, keepdim=True).clamp(min=1e-6)
    X = ((X - x_mean) / x_std).clamp(min=-100.0, max=100.0)
    nf = X.shape[1]
    if nf < max_features:
        X = F.pad(X, (0, max_features - nf), mode="constant", value=0.0)

    y_mean = y.mean()
    y_std = y.std(unbiased=True).clamp(min=1e-6)
    y = (y - y_mean) / y_std
    return X, y


def generate_reparam_dataset(
    hp_dict: dict,
    reparam_tensors: dict,
    seq_len: int,
    num_features: int,
    train_size: int,
    max_features: int,
    device: str,
) -> tuple[Tensor, Tensor, Tensor]:
    """Phase B generation: one grad-carrying (X, y, d) via DifferentiableMLPSCM.

    The regression analogue of scm_factory.generate_scm_dataset, but built for the
    pathwise (reparam) route: it runs WITHOUT torch.no_grad() and uses
    DifferentiableMLPSCM so gradients flow loss -> X -> W -> init_std/noise_std and
    on to phi. Targets are continuous; feature/target standardization is done with
    grad-preserving torch ops (Reg2Cls's numpy-based std would break the graph).
    No sanity-check or retry loop (continuous targets need no class balance, and a
    retry would discard the autograd graph).

    Args:
        hp_dict: HP scalars for SCM construction (init_std/noise_std come from
            reparam_tensors, not here).
        reparam_tensors: {"init_std": Tensor, "noise_std": Tensor}, grad to phi.
        seq_len: Total sequence length (train + test rows).
        num_features: Active features for this dataset.
        train_size: Train/test split position.
        max_features: Padding target for X's last dim.
        device: Torch device string.

    Returns:
        X: (seq_len, max_features) float tensor carrying grad to phi.
        y: (seq_len,) continuous float tensor carrying grad to phi.
        d: scalar long tensor — number of active features.
    """
    scm = DifferentiableMLPSCM(
        init_std_tensor=reparam_tensors["init_std"],
        noise_std_tensor=reparam_tensors["noise_std"],
        seq_len=seq_len,
        num_features=num_features,
        is_causal=hp_dict.get("is_causal", True),
        num_causes=hp_dict.get("num_causes", 10),
        y_is_effect=hp_dict.get("y_is_effect", True),
        in_clique=hp_dict.get("in_clique", False),
        sort_features=hp_dict.get("sort_features", True),
        num_layers=hp_dict.get("num_layers", 6),
        hidden_dim=hp_dict.get("hidden_dim", 20),
        mlp_activations=hp_dict.get("mlp_activations", nn.Tanh),
        block_wise_dropout=hp_dict.get("block_wise_dropout", True),
        mlp_dropout_prob=float(hp_dict.get("mlp_dropout_prob", 0.1)),
        sampling=hp_dict.get("sampling", "normal"),
        pre_sample_cause_stats=hp_dict.get("pre_sample_cause_stats", False),
        device=device,
    )
    X_raw, y_raw = scm()  # grad-carrying — no torch.no_grad()
    X, y = _diff_standardize_pad(X_raw, y_raw, max_features)
    y = restandardize_by_train(y, train_size)
    d = torch.tensor(num_features, device=device, dtype=torch.long)
    return X.float(), y.float(), d
