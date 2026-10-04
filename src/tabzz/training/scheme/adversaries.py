"""Adversary strategies (spec F0): how the prior responds to the reward.

``mode`` declares the learning signal and fixes what the loop must do:
  - "closed_form": update from detached g at refresh time (none, reweight, family).
  - "reinforce": score-function update of φ at refresh time, using the log-probs
    captured when each batch was sampled (same φ, so the graph is fresh).
  - "pathwise": gradient ascent through the generated data, every step, on a
    graph-attached batch with θ frozen (APT-style; needs a differentiable reward).
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from tabzz.config.base import LearnableHPConfig
from tabzz.interfaces.model import Model
from tabzz.interfaces.prior import Prior
from tabzz.priors.family_mixture import FamilyMixturePrior
from tabzz.priors.hp_guards import clamp_phi, entropy_floor, kl_from_init
from tabzz.priors.rewards import Reward
from tabzz.priors.shaping import reinforce_grad
from tabzz.priors.tilt import solve_beta_for_ess
from tabzz.priors.tilted_prior import WeightedBatch


@dataclass
class AdversaryContext:
    """What an adversary sees at its update.

    Attributes:
        model: The ICL model (its trainable params are frozen during the step).
        reward: The scheme's Reward (pathwise adversaries call ``objective``).
        weighted: Batches scored at this refresh (pathwise: the current batch).
        step: Global θ-step counter.
    """

    model: Model | None
    reward: Reward | None
    weighted: list[WeightedBatch]
    step: int


class Adversary:
    """Base adversary: controls ``prior`` and updates it from rewards.

    The scheme samples through ``TiltedPrior(adversary.prior)``, not through
    this class directly (M3) — an APT-style adversary controls the data it
    generates by owning and updating ``prior``, not by intercepting sampling.

    Args:
        prior: The Prior this adversary controls (sampled by the scheme).
    """

    mode: str = "closed_form"
    within_batch_tilt: bool = True

    def __init__(self, prior: Prior) -> None:
        self.prior = prior

    def step(self, ctx: AdversaryContext) -> dict:
        """Update the prior. Default: no update.

        Args:
            ctx: The adversary context.

        Returns:
            Metrics dict (may be empty).
        """
        return {}

    def reset(self) -> None:
        """Reinitialize adversary state (APT-style resets). Default: no-op."""

    def state_dict(self) -> dict:
        """Everything a mid-run checkpoint needs to resume this adversary. Default: empty."""
        return {}

    def load_state_dict(self, state: dict) -> None:
        """Restore :meth:`state_dict` output. Default: no-op.

        Args:
            state: Output of :meth:`state_dict`.
        """


class NoAdversary(Adversary):
    """Uniform training: no within-batch tilt, prior never changes."""

    within_batch_tilt = False


class ReweightAdversary(Adversary):
    """Within-batch SNIS tilt only; the prior (φ) is frozen (old 'round')."""


def guard_penalty(
    phi, phi_0, guard_cfg: LearnableHPConfig, effective_beta: float
) -> tuple[Tensor, Tensor]:
    """Trust-region penalty for the φ update: (kl_scale/β)·KL + entropy floor.

    β is floored at 1e-3: at β → 0 the tilt is uniform and the trust region
    should pin φ, not divide by zero. β is also capped at
    ``guard_cfg.guard_beta_max`` (I3): the ESS solver can return β as large as
    1e4 when the reward spread saturates, and dividing the KL term by that
    would erase the trust region just when it matters most.

    Args:
        phi: Current prior meta-parameters.
        phi_0: Initial meta-parameters.
        guard_cfg: LearnableHPConfig with kl_scale, entropy_weight, min_entropy,
            guard_beta_max.
        effective_beta: The tilt temperature.

    Returns:
        (penalty, kl) scalars.
    """
    kl = kl_from_init(phi, phi_0)
    ent = entropy_floor(phi, guard_cfg.min_entropy)
    clamped_beta = min(max(effective_beta, 1e-3), guard_cfg.guard_beta_max)
    penalty = (guard_cfg.kl_scale / clamped_beta) * kl + guard_cfg.entropy_weight * ent
    return penalty, kl


class ReinforceHPAdversary(Adversary):
    """REINFORCE on the learnable prior's HP meta-parameters φ (old 'saddle').

    With ``prior.reparam`` it is a pathwise adversary: the reparam'd HPs get a
    pathwise gradient from ``reward.objective`` in addition to REINFORCE.

    Args:
        prior: A LearnableHPPrior-like object with ``phi``, ``phi_0``, ``reparam``.
        phi_optimizer: Optimizer over ``prior.parameters()`` (Adam, weight_decay=0 — F11).
        guard_cfg: Trust-region settings.
    """

    def __init__(
        self, prior, phi_optimizer: torch.optim.Optimizer, guard_cfg: LearnableHPConfig
    ) -> None:
        super().__init__(prior)
        self.phi_optimizer = phi_optimizer
        self.guard_cfg = guard_cfg
        self.mode = "pathwise" if getattr(prior, "reparam", False) else "reinforce"

    def step(self, ctx: AdversaryContext) -> dict:
        """One φ update from the batches in ``ctx`` (valid datasets only)."""
        if not ctx.weighted:
            return {"kl_phi": 0.0, "n_valid": 0}
        lps, gs, betas = [], [], []
        for wb in ctx.weighted:
            if wb.log_prob is None:
                raise RuntimeError("ReinforceHPAdversary needs log_prob captured at sampling")
            lps.append(wb.log_prob[wb.valid.to(wb.log_prob.device)])
            gs.append(wb.excess[wb.valid].to(wb.log_prob.device))
            betas.append(wb.beta)
        log_probs = torch.cat(lps)
        g = torch.cat(gs)
        n_valid = int(g.numel())
        beta = sum(betas) / len(betas) if betas else 0.0

        self.phi_optimizer.zero_grad(set_to_none=True)
        phi_loss = torch.zeros((), device=log_probs.device)
        if n_valid >= 2:
            phi_loss = phi_loss - reinforce_grad(log_probs, g).mean()
        penalty, kl = guard_penalty(self.prior.phi, self.prior.phi_0, self.guard_cfg, beta)
        if self.mode == "pathwise":
            obj = ctx.reward.objective(ctx.model, ctx.weighted[-1].batch)
            phi_loss = phi_loss - obj.mean()
        if n_valid >= 2 or self.mode == "pathwise":
            (phi_loss + penalty.squeeze()).backward()
            self.phi_optimizer.step()
            clamp_phi(self.prior.phi)
        return {"kl_phi": float(kl.item()), "n_valid": n_valid}

    def reset(self) -> None:
        """Restore φ to φ₀."""
        with torch.no_grad():
            for k, v in self.prior.phi_0.items():
                self.prior.phi[k].copy_(v)

    def state_dict(self) -> dict:
        """φ values and the φ optimizer's moments."""
        return {
            "phi": {k: v.detach().cpu().clone() for k, v in self.prior.phi.items()},
            "phi_optimizer": self.phi_optimizer.state_dict(),
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore φ in place (the optimizer holds these Parameters) and its optimizer."""
        with torch.no_grad():
            for k, v in state["phi"].items():
                self.prior.phi[k].copy_(v)
        self.phi_optimizer.load_state_dict(state["phi_optimizer"])


class FamilyMixtureAdversary(Adversary):
    """Exponential weights over generator families (Phase-3 headline interface).

    Keeps an EMA ḡ_k of the mean valid reward per family and sets
    π_k ∝ exp(β·ḡ_k) with β chosen by the ESS rule over families. Families not
    yet sampled take the mean of the seen ḡ.

    Args:
        prior: The FamilyMixturePrior to steer.
        ema: EMA weight on the newest family mean (1.0 = no smoothing).
        ess_target_frac: ESS/K target for the family distribution.
        beta_max: Cap for the β solver.
    """

    within_batch_tilt = False

    def __init__(
        self,
        prior: FamilyMixturePrior,
        ema: float = 0.1,
        ess_target_frac: float = 0.5,
        beta_max: float = 1e4,
    ) -> None:
        super().__init__(prior)
        self.ema = ema
        self.ess_target_frac = ess_target_frac
        self.beta_max = beta_max
        self.gbar: dict[str, float] = {}

    def step(self, ctx: AdversaryContext) -> dict:
        """Update ḡ per family from this refresh's batches and reset the logits."""
        for wb in ctx.weighted:
            fam = wb.meta.get("family")
            if fam is None or not bool(wb.valid.any()):
                continue
            m = float(wb.excess[wb.valid].mean().item())
            self.gbar[fam] = (
                m if fam not in self.gbar else (1 - self.ema) * self.gbar[fam] + self.ema * m
            )
        if not self.gbar:
            return {}
        fill = sum(self.gbar.values()) / len(self.gbar)
        g = torch.tensor([self.gbar.get(n, fill) for n in self.prior.names], dtype=torch.float32)
        beta = solve_beta_for_ess(g, self.ess_target_frac, beta_max=self.beta_max)
        self.prior.logits = beta * g
        probs = self.prior.probs()
        pis = {f"pi_{n}": float(p) for n, p in zip(self.prior.names, probs, strict=True)}
        gbars = {f"gbar_{n}": v for n, v in self.gbar.items()}
        return {"family_beta": beta, **pis, **gbars}

    def reset(self) -> None:
        """Forget ḡ and return to the uniform mixture."""
        self.gbar = {}
        self.prior.logits = torch.zeros(len(self.prior.names))

    def state_dict(self) -> dict:
        """ḡ and logits."""
        return {"gbar": dict(self.gbar), "logits": self.prior.logits.clone()}

    def load_state_dict(self, state: dict) -> None:
        """Restore ḡ and the family logits."""
        self.gbar = dict(state["gbar"])
        self.prior.logits = state["logits"].clone()
