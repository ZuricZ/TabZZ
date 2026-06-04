import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor

from tabicl.prior._prior_config import DEFAULT_SAMPLED_HP
from tabicl.prior._activations import get_activations

from tabzz.config.base import LearnableHPConfig, PriorConfig
from tabzz.interfaces.prior import Prior
from tabzz.interfaces.dataset import SyntheticBatch


@dataclass
class HPSample:
    """Cached output of one LearnableHPPrior.sample() call."""

    log_probs: Tensor  # (B,) log p_phi(hp_i), requires_grad from phi


class LearnableHPPrior(nn.Module, Prior):
    """Prior whose HP meta-distribution parameters phi are updated via REINFORCE.

    Phase A (reparam=False, default): REINFORCE updates all phi via log_prob.
    Phase B (reparam=True): reparameterisation gradients additionally flow through
        DifferentiableMLPSCM weight init. Activate with unfreeze_reparam().

    Implements Prior ABC: sample() returns SyntheticBatch; log_prob() returns
    cached (B,) log-probs from the preceding sample() call.
    """

    def __init__(
        self,
        cfg: LearnableHPConfig,
        prior_cfg: PriorConfig,
        device: str = "cpu",
        reparam: bool = False,
    ) -> None:
        """Initialise phi parameters from DEFAULT_SAMPLED_HP meta-distributions.

        Args:
            cfg: Learnable HP training hyperparameters (lr, guard weights, etc.).
            prior_cfg: Dataset-level config (seq_len range, feature range, etc.).
            device: Torch device string.
            reparam: If True, use DifferentiableMLPSCM for gradient path through W.
        """
        nn.Module.__init__(self)
        self.cfg = cfg
        self.prior_cfg = prior_cfg
        self.device = device
        self.reparam = reparam
        self.batch_size = prior_cfg.batch_size
        self._last_sample: HPSample | None = None

        # Activation choice list for mlp_activations (meta_choice_mixed).
        self._activation_choices: list = get_activations(random=True, scale=True, diverse=True)

        # Build phi ParameterDict from DEFAULT_SAMPLED_HP structure.
        phi_init: dict[str, Tensor] = {}
        for hp_name, hp_cfg in DEFAULT_SAMPLED_HP.items():
            dist = hp_cfg["distribution"]
            if dist == "meta_trunc_norm_log_scaled":
                lo = math.log(hp_cfg["min_mean"])
                hi = math.log(hp_cfg["max_mean"])
                phi_init[f"{hp_name}_log_mean"] = torch.tensor((lo + hi) / 2.0)
                phi_init[f"{hp_name}_log_std"] = torch.tensor((hi - lo) / 4.0)
            elif dist == "meta_beta":
                mid = (hp_cfg["min"] + hp_cfg["max"]) / 2.0
                phi_init[f"{hp_name}_log_b"] = torch.tensor(math.log(mid))
                phi_init[f"{hp_name}_log_k"] = torch.tensor(math.log(mid))
            elif dist in ("meta_choice", "meta_choice_mixed"):
                n = len(hp_cfg["choice_values"])
                phi_init[f"{hp_name}_logits"] = torch.zeros(n)

        self.phi = nn.ParameterDict(
            {k: nn.Parameter(v.to(device)) for k, v in phi_init.items()}
        )

        # Frozen snapshot for KL guard — no grad.
        self.phi_0: dict[str, Tensor] = {
            k: v.detach().clone() for k, v in self.phi.items()
        }

    def log_prob(self, batch: SyntheticBatch) -> Tensor:
        """Return cached per-dataset log p_phi(hp_i) from the last sample() call.

        Args:
            batch: Accepted for ABC compliance; not used — log_probs are cached.

        Returns:
            (B,) tensor with requires_grad=True, attached to phi.

        Raises:
            RuntimeError: If called before sample().
        """
        if self._last_sample is None:
            raise RuntimeError(
                "log_prob() called before sample(). Call sample() first."
            )
        return self._last_sample.log_probs

    def unfreeze_reparam(self) -> None:
        """Activate Phase B: reparameterisation gradients through MLPSCM weights.

        After calling this, the next sample() will use DifferentiableMLPSCM
        instead of MLPSCM, enabling gradient flow through W = init_std * mask * eps.
        """
        self.reparam = True

    def sample(self, batch_size: int, *, generator: torch.Generator) -> SyntheticBatch:
        raise NotImplementedError("sample() will be added in Task 5")
