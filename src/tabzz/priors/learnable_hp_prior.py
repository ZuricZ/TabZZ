import math
from dataclasses import dataclass

import joblib
import numpy as np
import torch
import torch.nn as nn
from tabicl.prior._activations import get_activations
from tabicl.prior._prior_config import DEFAULT_SAMPLED_HP
from torch import Tensor

from tabzz.adapters.scm_factory import generate_scm_dataset
from tabzz.config.base import LearnableHPConfig, PriorConfig
from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.interfaces.prior import Prior

# Continuous scale HPs that DifferentiableMLPSCM consumes pathwise in Phase B.
# In reparam mode these are drawn with rsample and EXCLUDED from log_prob: using
# both a pathwise and a score-function term for the same variable double-counts.
_REPARAM_HPS = ("init_std", "noise_std")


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

        self.phi = nn.ParameterDict({k: nn.Parameter(v.to(device)) for k, v in phi_init.items()})

        # Frozen snapshot for KL guard — no grad.
        self.phi_0: dict[str, Tensor] = {k: v.detach().clone() for k, v in self.phi.items()}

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
            raise RuntimeError("log_prob() called before sample(). Call sample() first.")
        return self._last_sample.log_probs

    def unfreeze_reparam(self) -> None:
        """Activate Phase B: reparameterisation gradients through MLPSCM weights.

        After calling this, the next sample() will use DifferentiableMLPSCM
        instead of MLPSCM, enabling gradient flow through W = init_std * mask * eps.
        """
        # TODO(reparam): Phase B is not wired. sample() always calls
        # generate_scm_dataset, which runs plain MLPSCM under torch.no_grad(), so
        # DifferentiableMLPSCM (differentiable_scm.py) is never invoked here.
        # Route generation to DifferentiableMLPSCM when reparam=True (drop no_grad,
        # keep the graph alive). See plan silly-wishing-wind.md.
        self.reparam = True

    def _sample_hp_values(self) -> tuple[dict, Tensor, dict]:
        """Sample one HP dict from phi.

        Phase A: every HP is drawn with sample() and contributes a score-function
        term to log_prob (grad through phi, not through the value).

        Phase B (reparam): the continuous scale HPs in _REPARAM_HPS are instead
        drawn with rsample(), kept as grad-carrying tensors, and EXCLUDED from
        log_prob so they contribute only a pathwise gradient (no double-counting).

        Returns:
            hp_dict: Python-scalar / object values ready for MLPSCM construction.
            log_prob: Scalar tensor with requires_grad=True from phi.
            reparam_tensors: {name: scalar Tensor} for reparam'd HPs (grad to phi);
                empty when reparam is off.
        """
        hp_dict: dict = {}
        reparam_tensors: dict = {}
        log_prob = torch.zeros(1, device=self.device)

        for hp_name, hp_cfg in DEFAULT_SAMPLED_HP.items():
            dist_name = hp_cfg["distribution"]

            if dist_name == "meta_trunc_norm_log_scaled":
                log_mean = self.phi[f"{hp_name}_log_mean"]
                log_std = self.phi[f"{hp_name}_log_std"]
                std = log_std.exp().clamp(min=1e-6)
                dist = torch.distributions.Normal(log_mean, std)
                # Truncate to the documented [lower_bound, max_mean] band. The HP is
                # named *trunc*_norm but drawn as a plain log-normal, whose heavy
                # upper tail otherwise emits values far outside tabicl's valid ranges
                # (observed: noise_std=47 vs max 0.3, num_causes=46 vs max 12), which
                # both degrade the prior to noise and cause ~90s pathological draws.
                lower = float(hp_cfg.get("lower_bound", 0.0))
                upper = float(hp_cfg["max_mean"])
                if self.reparam and hp_name in _REPARAM_HPS:
                    # Pathwise: keep grad through the value; do not touch log_prob.
                    # No upper clamp here — a hard clamp would zero the pathwise
                    # gradient at the boundary. Phase B (deferred) needs a proper
                    # differentiable truncation; the noise/tail bug is in the
                    # non-reparam REINFORCE path below, which is what we truncate.
                    log_val = dist.rsample()
                    raw_t = log_val.exp().clamp(min=lower)
                    reparam_tensors[hp_name] = raw_t
                    hp_dict[hp_name] = raw_t.item()
                    continue
                log_val = dist.sample()  # no grad through sample
                log_prob = log_prob + dist.log_prob(log_val)  # grad through phi
                raw = log_val.exp().item()
                raw = min(max(raw, lower), upper)
                if hp_cfg.get("round", False):
                    hp_dict[hp_name] = max(int(round(raw)), int(hp_cfg.get("lower_bound", 1)))
                else:
                    hp_dict[hp_name] = raw

            elif dist_name == "meta_beta":
                b = self.phi[f"{hp_name}_log_b"].exp()
                k = self.phi[f"{hp_name}_log_k"].exp()
                dist = torch.distributions.Beta(b.clamp(min=1e-3), k.clamp(min=1e-3))
                val = dist.sample()
                log_prob = log_prob + dist.log_prob(val.clamp(1e-6, 1.0 - 1e-6))
                hp_dict[hp_name] = val.item() * float(hp_cfg.get("scale", 1.0))

            elif dist_name in ("meta_choice", "meta_choice_mixed"):
                logits = self.phi[f"{hp_name}_logits"]
                choice_values = hp_cfg["choice_values"]
                idx = torch.distributions.Categorical(logits=logits).sample()
                log_prob = log_prob + torch.log_softmax(logits, dim=0)[idx]
                hp_dict[hp_name] = choice_values[idx.item()]

        return hp_dict, log_prob.squeeze(), reparam_tensors

    def sample(self, batch_size: int, *, generator: torch.Generator) -> SyntheticBatch:
        """Sample a batch of synthetic datasets from the current phi distributions.

        Phase 1 (serial, main process): draw HP values and log_probs from phi,
        and sample per-dataset num_features. All grad-carrying computation happens here.

        Phase 2 (parallel workers, no grad): generate (X, y, d) via MLPSCM + Reg2Cls.
        Workers receive plain Python values — no autograd graph crosses process boundaries.
        Falls back to serial when reparam=True (Phase B requires the graph to stay alive).

        Args:
            batch_size: Number of datasets to generate.
            generator: PyTorch RNG used to seed global state for reproducibility.

        Returns:
            SyntheticBatch with X (B, T, H), y (B, T), d (B,),
            seq_lens (B,), train_sizes (B,).
        """
        torch.manual_seed(int(generator.initial_seed()) ^ batch_size)
        np.random.seed(int(generator.initial_seed()) ^ batch_size)

        cfg = self.prior_cfg
        seq_len = cfg.max_seq_len
        train_frac = np.random.uniform(cfg.min_train_size, cfg.max_train_size)
        train_size = max(2, int(seq_len * train_frac))

        # Phase 1: serial — HP sampling + log_prob (grad-carrying) + RNG draws
        hp_dicts, log_probs_list, num_features_list, reparam_list = [], [], [], []
        for _ in range(batch_size):
            hp_dict, lp, rt = self._sample_hp_values()
            hp_dicts.append(hp_dict)
            log_probs_list.append(lp)
            reparam_list.append(rt)
            num_features_list.append(int(np.random.randint(cfg.min_features, cfg.max_features + 1)))

        # Phase 2: dataset generation.
        if self.reparam:
            # Phase B: serial, grad-carrying via DifferentiableMLPSCM (no no_grad,
            # no joblib — the autograd graph must stay alive and in-process).
            from tabzz.priors.differentiable_scm import generate_reparam_dataset

            results = [
                generate_reparam_dataset(
                    hp_dict=h,
                    reparam_tensors=rt,
                    seq_len=seq_len,
                    num_features=nf,
                    train_size=train_size,
                    max_features=cfg.max_features,
                    device=self.device,
                )
                for h, rt, nf in zip(hp_dicts, reparam_list, num_features_list, strict=True)
            ]
        else:
            # Phase A: no grad, parallelisable.
            def _gen(hp_dict: dict, nf: int) -> tuple:
                return generate_scm_dataset(
                    hp_dict=hp_dict,
                    seq_len=seq_len,
                    num_features=nf,
                    train_size=train_size,
                    max_features=cfg.max_features,
                    max_classes=cfg.max_classes,
                    device="cpu",
                    task=cfg.task,
                    reparam=False,
                    privileged=cfg.privileged,
                    mc_samples=cfg.privileged_mc_samples,
                )

            n_jobs = self.cfg.n_jobs
            if n_jobs != 1:
                backend = self.cfg.joblib_backend
                kw = {"n_jobs": n_jobs, "backend": backend}
                if backend == "loky":
                    kw["inner_max_num_threads"] = 1
                with joblib.parallel_config(**kw):
                    results = joblib.Parallel()(
                        joblib.delayed(_gen)(h, nf)
                        for h, nf in zip(hp_dicts, num_features_list, strict=True)
                    )
            else:
                results = [_gen(h, nf) for h, nf in zip(hp_dicts, num_features_list, strict=True)]

        if cfg.privileged and not self.reparam:
            X_list, y_list, d_list, f_list = zip(*results, strict=True)
            f_signal = torch.stack(list(f_list)).to(self.device).float()  # (B, T)
        else:
            X_list, y_list, d_list = zip(*results, strict=True)
            f_signal = None

        X = torch.stack(list(X_list)).to(self.device)  # (B, T, H)
        y = torch.stack(list(y_list)).to(self.device)  # (B, T)
        d = torch.stack(list(d_list)).to(self.device)  # (B,)
        train_sizes = torch.full((batch_size,), train_size, dtype=torch.long, device=self.device)
        seq_lens = torch.full((batch_size,), seq_len, dtype=torch.long, device=self.device)
        log_probs = torch.stack(log_probs_list)  # (B,)

        self._last_sample = HPSample(log_probs=log_probs)

        y_out = y.float() if cfg.task == "regression" else y.long()
        return SyntheticBatch(
            X=X.float(),
            y=y_out,
            d=d.long(),
            seq_lens=seq_lens,
            train_sizes=train_sizes,
            task=cfg.task,
            f_signal=f_signal,
        )
