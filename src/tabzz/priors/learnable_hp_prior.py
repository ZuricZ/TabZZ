import math
import threading
from dataclasses import dataclass

import joblib
import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from tabzz.adapters.scm_factory import (
    DEFAULT_SAMPLED_HP,
    generate_scm_dataset,
    get_activations,
    sample_prior_type,
)
from tabzz.config.base import LearnableHPConfig, PriorConfig
from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.interfaces.prior import Prior
from tabzz.priors.degenerate import is_degenerate
from tabzz.utils.seed import preserved_global_rng, seed_all, seed_globals_from

# Continuous scale HPs that DifferentiableMLPSCM consumes pathwise in Phase B.
# In reparam mode these are drawn with rsample and EXCLUDED from log_prob: using
# both a pathwise and a score-function term for the same variable double-counts.
_REPARAM_HPS = ("init_std", "noise_std")

# HPs a TreeSCM never reads, and HPs regression never reads (audit F12).
_MLP_ONLY_HPS = frozenset(
    {
        "mlp_activations",
        "block_wise_dropout",
        "mlp_dropout_prob",
        "num_layers",
        "hidden_dim",
        "init_std",
        "is_causal",
    }
)
_CLASSIFICATION_ONLY_HPS = frozenset({"multiclass_type"})

# SCM-type mixture used both for the initial draw and for rejection-loop resampling.
_MIX_PROBAS: tuple[float, float] = (0.7, 0.3)


def _trunc_normal_sample(
    dist: torch.distributions.Normal, a: float, b: float
) -> tuple[Tensor, Tensor]:
    """Inverse-CDF sample from Normal truncated to [a, b] and its truncated log-prob.

    Args:
        dist: Normal in log-space (grad flows through loc/scale into log_prob).
        a: Lower bound (may be -inf).
        b: Upper bound (may be +inf).

    Returns:
        (value detached, log_prob with grad to the distribution parameters).
    """
    dtype, device = dist.loc.dtype, dist.loc.device
    # At an infinite bound, cdf() is exactly 0 or 1 regardless of loc/scale, but
    # its *gradient* there is NaN (erf backward: exp(-inf) x d/dscale(inf) form).
    # Treat the infinite side as a detached constant so no NaN gradient is
    # created, this also matches the true (zero) derivative of the CDF at +-inf.
    lo = (
        dist.cdf(torch.tensor(a, dtype=dtype, device=device))
        if a > float("-inf")
        else torch.zeros((), dtype=dtype, device=device)
    )
    hi = (
        dist.cdf(torch.tensor(b, dtype=dtype, device=device))
        if b < float("inf")
        else torch.ones((), dtype=dtype, device=device)
    )
    mass = (hi - lo).clamp(min=1e-12)
    with torch.no_grad():
        u = lo + (hi - lo) * torch.rand(())
        u = u.clamp(1e-7, 1 - 1e-7)
        x = dist.icdf(u).clamp(max=b)
        if a > float("-inf"):
            x = x.clamp(min=a)
    return x, dist.log_prob(x) - mass.log()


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

    Note:
        At phi_0 (initial phi, before any REINFORCE update), the sampled HP
        values are truncated at DEFAULT_SAMPLED_HP's max_mean (num_layers <= 6,
        hidden_dim <= 130, num_causes <= 12, init_std <= 10). The upstream
        TabICLPrior this class is meant to approximate now draws from wider
        bounds (num_layers up to 11, hidden_dim up to 256), so the two priors
        differ at phi_0, this is not the upstream TabICL prior, and results
        should compare them as different generator families rather than
        expecting phi_0 to reproduce upstream behaviour (I4).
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
        self.last_rejection_rate = 0.0
        self.last_prior_types: list[str] = []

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
                phi_init[f"{hp_name}_log_std"] = torch.tensor(math.log((hi - lo) / 4.0))
            elif dist == "meta_beta":
                mid = (hp_cfg["min"] + hp_cfg["max"]) / 2.0
                phi_init[f"{hp_name}_log_b"] = torch.tensor(math.log(mid))
                phi_init[f"{hp_name}_log_k"] = torch.tensor(math.log(mid))
            elif dist in ("meta_choice", "meta_choice_mixed"):
                n = len(hp_cfg["choice_values"])
                phi_init[f"{hp_name}_logits"] = torch.zeros(n)

        self.phi = nn.ParameterDict({k: nn.Parameter(v.to(device)) for k, v in phi_init.items()})

        # Frozen snapshot for KL guard, no grad.
        self.phi_0: dict[str, Tensor] = {k: v.detach().clone() for k, v in self.phi.items()}

    def log_prob(self, batch: SyntheticBatch) -> Tensor:
        """Return cached per-dataset log p_phi(hp_i) from the last sample() call.

        Args:
            batch: Accepted for ABC compliance; not used, log_probs are cached.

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

    def _used_hps(self, prior_type: str) -> frozenset[str]:
        """HP names that actually shape a dataset of this SCM type and task (F12)."""
        unused = set()
        if prior_type == "tree_scm":
            unused |= _MLP_ONLY_HPS
        if self.prior_cfg.task == "regression":
            unused |= _CLASSIFICATION_ONLY_HPS
        return frozenset(k for k in DEFAULT_SAMPLED_HP if k not in unused)

    def _sample_hp_values(self, used: frozenset[str] | None = None) -> tuple[dict, Tensor, dict]:
        """Sample one HP dict from phi.

        Phase A: every HP is drawn with sample() and contributes a score-function
        term to log_prob (grad through phi, not through the value).

        Phase B (reparam): the continuous scale HPs in _REPARAM_HPS are instead
        drawn with rsample(), kept as grad-carrying tensors, and EXCLUDED from
        log_prob so they contribute only a pathwise gradient (no double-counting).

        Args:
            used: HP names that should contribute to log_prob (F12: masks out
                HPs the chosen SCM type / task never reads). None means all HPs.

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
            score = used is None or hp_name in used

            if dist_name == "meta_trunc_norm_log_scaled":
                log_mean = self.phi[f"{hp_name}_log_mean"]
                log_std = self.phi[f"{hp_name}_log_std"]
                std = log_std.exp().clamp(min=1e-6)
                dist = torch.distributions.Normal(log_mean, std)
                if self.reparam and hp_name in _REPARAM_HPS:
                    # Pathwise: keep grad through the value; do not touch log_prob.
                    log_val = dist.rsample()
                    lower = float(hp_cfg.get("lower_bound", 0.0))
                    raw_t = log_val.exp().clamp(min=lower)
                    reparam_tensors[hp_name] = raw_t
                    hp_dict[hp_name] = raw_t.item()
                    continue
                lower = float(hp_cfg.get("lower_bound", 0.0))
                a = math.log(lower) if lower > 0 else float("-inf")
                b = math.log(hp_cfg["max_mean"])
                log_val, lp = _trunc_normal_sample(dist, a, b)
                if score:
                    log_prob = log_prob + lp
                raw = log_val.exp().item()
                raw = max(raw, float(hp_cfg.get("lower_bound", 0.0)))
                if hp_cfg.get("round", False):
                    hp_dict[hp_name] = max(int(round(raw)), int(hp_cfg.get("lower_bound", 1)))
                else:
                    hp_dict[hp_name] = raw

            elif dist_name == "meta_beta":
                b = self.phi[f"{hp_name}_log_b"].exp()
                k = self.phi[f"{hp_name}_log_k"].exp()
                dist = torch.distributions.Beta(b.clamp(min=1e-3), k.clamp(min=1e-3))
                val = dist.sample()
                if score:
                    log_prob = log_prob + dist.log_prob(val.clamp(1e-6, 1.0 - 1e-6))
                hp_dict[hp_name] = val.item() * float(hp_cfg.get("scale", 1.0))

            elif dist_name in ("meta_choice", "meta_choice_mixed"):
                logits = self.phi[f"{hp_name}_logits"]
                choice_values = hp_cfg["choice_values"]
                idx = torch.distributions.Categorical(logits=logits).sample()
                if score:
                    log_prob = log_prob + torch.log_softmax(logits, dim=0)[idx]
                hp_dict[hp_name] = choice_values[idx.item()]

        return hp_dict, log_prob.squeeze(), reparam_tensors

    def sample(self, batch_size: int, *, generator: torch.Generator) -> SyntheticBatch:
        """Sample a batch of synthetic datasets from the current phi distributions.

        Phase 1 (serial, main process): draw HP values and log_probs from phi,
        and sample per-dataset num_features. All grad-carrying computation happens here.

        Phase 2 (parallel workers, no grad): generate (X, y, d) via MLPSCM + Reg2Cls.
        Workers receive plain Python values, no autograd graph crosses process boundaries.
        Falls back to serial when reparam=True (Phase B requires the graph to stay alive).

        Args:
            batch_size: Number of datasets to generate.
            generator: PyTorch RNG used to seed global state for reproducibility.

        Returns:
            SyntheticBatch with X (B, T, H), y (B, T), d (B,),
            seq_lens (B,), train_sizes (B,).

        Note:
            Rejection resampling (F7) makes the stored log-prob omit the
            -grad log P_phi(accept) term, a bias that is small when
            last_rejection_rate is small, which is why that rate is logged.
            A dataset still degenerate after ``cfg.max_resample`` retries is
            kept in the batch, not dropped (M10). It is masked out downstream
            only by references that expose ``last_valid`` (``RegretBaseline``,
            ``TabPFNRegretBaseline``), the oracle, progress and raw-loss-
            reward arms do not mask it.
        """
        from tabzz.priors.differentiable_scm import generate_reparam_dataset

        with preserved_global_rng():
            seed_globals_from(generator)

            cfg = self.prior_cfg
            seq_len = cfg.max_seq_len
            train_frac = np.random.uniform(cfg.min_train_size, cfg.max_train_size)
            train_size = max(2, int(seq_len * train_frac))

            # Phase 1: serial, HP sampling + log_prob (grad-carrying) + RNG draws
            hp_dicts, log_probs_list, num_features_list, reparam_list, ptypes = [], [], [], [], []
            for _ in range(batch_size):
                ptype = sample_prior_type(
                    allow_tree=True, reparam=self.reparam, mix_probas=_MIX_PROBAS
                )
                hp_dict, lp, rt = self._sample_hp_values(used=self._used_hps(ptype))
                hp_dicts.append(hp_dict)
                log_probs_list.append(lp)
                reparam_list.append(rt)
                ptypes.append(ptype)
                num_features_list.append(
                    int(np.random.randint(cfg.min_features, cfg.max_features + 1))
                )

            # Per-dataset seeds (audit F14): each dataset's generation depends only
            # on its own seed, not on thread scheduling, so batches are bit-identical
            # across runs and across n_jobs/joblib_backend choices.
            ds_seeds = torch.randint(0, 2**31 - 1, (batch_size,), generator=generator).tolist()

            # Phase 2: dataset generation.
            if self.reparam:
                # Phase B: serial, grad-carrying via DifferentiableMLPSCM (no no_grad,
                # no joblib, the autograd graph must stay alive and in-process).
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
                n_jobs = self.cfg.n_jobs
                backend = self.cfg.joblib_backend if n_jobs != 1 else None
                # seed_all() + generate_scm_dataset() mutate the process-global
                # torch/numpy/random RNGs. Under "threading" the workers are real
                # OS threads sharing that state, so two datasets' seed+draw
                # sequences can interleave whenever a call releases the GIL,
                # corrupting both (audit F14). Serialize the whole per-dataset
                # section in that case. "loky" workers are separate processes with
                # independent global RNGs, so no lock is needed there.
                _gen_lock = threading.Lock() if backend == "threading" else None

                def _gen(hp_dict: dict, nf: int, ptype: str, seed: int) -> tuple:
                    def _do() -> tuple:
                        seed_all(seed)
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
                            prior_type=ptype,
                        )

                    if _gen_lock is not None:
                        with _gen_lock:
                            return _do()
                    return _do()

                if n_jobs != 1:
                    kw = {"n_jobs": n_jobs, "backend": backend}
                    if backend == "loky":
                        kw["inner_max_num_threads"] = 1
                    with joblib.parallel_config(**kw):
                        results = joblib.Parallel()(
                            joblib.delayed(_gen)(h, nf, pt, s)
                            for h, nf, pt, s in zip(
                                hp_dicts, num_features_list, ptypes, ds_seeds, strict=True
                            )
                        )
                else:
                    results = [
                        _gen(h, nf, pt, s)
                        for h, nf, pt, s in zip(
                            hp_dicts, num_features_list, ptypes, ds_seeds, strict=True
                        )
                    ]

            # F7: reject and resample datasets that are non-finite or (regression)
            # have a near-constant train target, before sanitizing/averaging them
            # away silently.
            rejected = 0
            results = list(results)
            for i in range(batch_size):
                attempts = 0
                while attempts < cfg.max_resample and is_degenerate(
                    results[i][0], results[i][1], train_size, cfg.min_target_std, cfg.task
                ):
                    rejected += 1
                    attempts += 1
                    # Reseed before redrawing prior_type/HP values (audit F14/M1):
                    # without this, the redraw consumes whatever global RNG state
                    # Phase 2 left behind, which depends on thread completion
                    # order under n_jobs > 1, making rejection-loop redraws
                    # backend-dependent. +1 offsets this seed from the one used
                    # below to reseed the SCM regeneration itself.
                    seed_all(ds_seeds[i] + 1000 * attempts + 1)
                    ptype = sample_prior_type(
                        allow_tree=True, reparam=self.reparam, mix_probas=_MIX_PROBAS
                    )
                    hp_dict, lp, rt = self._sample_hp_values(used=self._used_hps(ptype))
                    hp_dicts[i], log_probs_list[i] = hp_dict, lp
                    reparam_list[i], ptypes[i] = rt, ptype
                    results[i] = (
                        generate_reparam_dataset(
                            hp_dict=hp_dict,
                            reparam_tensors=rt,
                            seq_len=seq_len,
                            num_features=num_features_list[i],
                            train_size=train_size,
                            max_features=cfg.max_features,
                            device=self.device,
                        )
                        if self.reparam
                        else _gen(
                            hp_dict, num_features_list[i], ptype, ds_seeds[i] + 1000 * attempts
                        )
                    )
            self.last_rejection_rate = rejected / max(1, batch_size + rejected)
            self.last_prior_types = ptypes

        X_list, y_list, d_list = zip(*results, strict=True)

        X = torch.stack(list(X_list)).to(self.device)  # (B, T, H)
        y = torch.stack(list(y_list)).to(self.device)  # (B, T)
        d = torch.stack(list(d_list)).to(self.device)  # (B,)

        # φ can drift to HP values that make the MLPSCM explode to inf/NaN in the
        # generated data. Sanitize to finite so the reference and the model never
        # see non-finite values (mirrors DifferentiableMLPSCM's NaN guard). A
        # dataset that collapses to a (near-)constant target here is then routed
        # to the reference's Gaussian floor. log_probs stay aligned, only the
        # generated data is cleaned, not which HP was drawn.
        X = torch.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        y = torch.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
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
        )
