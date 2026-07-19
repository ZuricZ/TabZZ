"""Alternating saddle-point scheme (D1 adversarial prior refinement).

`AlternatingScheme` interleaves an IS-weighted θ (model) update with an optional
REINFORCE φ (prior) update on the same tilted batch — the general two-player
game (paper, "From Hard Mining to a Game"). Depends on the TiltedPrior decorator for sampling, the
tilt utilities for β/ESS, and `reweight_loss` for IS aggregation.
"""

import torch
import torch.nn as nn

from tabzz.config.base import LearnableHPConfig, TiltConfig
from tabzz.interfaces.loss import Loss
from tabzz.interfaces.model import Model
from tabzz.priors.tilt import solve_beta_for_ess
from tabzz.priors.tilted_prior import TiltedPrior
from tabzz.training.reweight import reweight_loss


def _guard_penalty(phi, phi_0, guard_cfg, effective_beta):
    """Trust-region penalty for the phi update.

    The KL coefficient is 1/effective_beta (times kl_scale), so the trust region
    tracks the tilt temperature exactly as the paper's shapingobj specifies. The
    entropy floor is a separate rail (not part of shapingobj).

    Args:
        phi: Current prior meta-parameters (dict of tensors).
        phi_0: Initial meta-parameters.
        guard_cfg: LearnableHPConfig with kl_scale, entropy_weight, min_entropy.
        effective_beta: The tilt temperature this step.

    Returns:
        Tuple (penalty, kl) — the scalar penalty to add to phi_loss, and KL(phi||phi_0).
    """
    from tabzz.priors.hp_guards import entropy_floor, kl_from_init

    kl = kl_from_init(phi, phi_0)
    ent = entropy_floor(phi, guard_cfg.min_entropy)
    penalty = (guard_cfg.kl_scale / effective_beta) * kl + guard_cfg.entropy_weight * ent
    return penalty, kl


class AlternatingScheme:
    """Alternating saddle-point optimization (paper, "From Hard Mining to a Game").

    Outer step (theta): IS-weighted loss reduction on the tilted batch.
    Inner step (phi): REINFORCE update on prior parameters + rail guard penalties.
                      Skipped when prior.log_prob() raises NotImplementedError.
                      phi_optimizer must be provided to actually update phi params.
    """

    def __init__(
        self,
        model: Model,
        tilted_prior: TiltedPrior,
        loss_fn: Loss,
        optimizer: torch.optim.Optimizer,
        tilt_cfg: TiltConfig,
        grad_clip: float = 1.0,
        phi_optimizer: torch.optim.Optimizer | None = None,
        guard_cfg: LearnableHPConfig | None = None,
    ) -> None:
        """Initializes AlternatingScheme.

        Args:
            model: In-context learning model (theta parameters).
            tilted_prior: TiltedPrior that samples IS-weighted batches.
            loss_fn: Loss function mapping logits + batch to per-dataset losses.
            optimizer: Optimizer for the theta (model) parameters.
            tilt_cfg: TiltConfig controlling beta and phi step count.
            grad_clip: Maximum gradient norm for theta update. Defaults to 1.0.
            phi_optimizer: Optional optimizer for prior phi parameters. If None,
                REINFORCE grad is computed but phi params are not stepped.
            guard_cfg: Optional LearnableHPConfig with KL + entropy guard weights.
                Guards are only applied when both phi_optimizer and guard_cfg are set.
        """
        self.model = model
        self.tilted_prior = tilted_prior
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.tilt_cfg = tilt_cfg
        self.grad_clip = grad_clip
        self.phi_optimizer = phi_optimizer
        self.guard_cfg = guard_cfg
        self._step_count = 0
        self._cached_weighted = None  # reused across reference_refresh_every steps

    def step(self, generator: torch.Generator) -> dict:
        """One alternating step: sample -> IS-weighted theta update -> optional phi update.

        Args:
            generator: PyTorch RNG for reproducible sampling.

        Returns:
            dict with keys:
                "loss" (float): IS-weighted NLL after the theta update.
                "mean_excess" (float): Mean g_theta across the batch.
                "kl_phi" (float): KL(phi || phi_0), 0.0 if no guard_cfg.
                "mean_phi_entropy" (float): Mean entropy of discrete HP distributions,
                    0.0 if no guard_cfg.
                "beta" (float): Effective inverse temperature used this step.
                "ess_frac" (float): Effective sample size fraction ESS / B.
        """
        base = self.tilted_prior.base

        # Resolve batch_size: LearnableHPPrior exposes .batch_size;
        # TabICLPrior exposes ._dataset.batch_size.
        if hasattr(base, "batch_size"):
            batch_size = base.batch_size
        else:
            batch_size = base._dataset.batch_size

        effective_beta = self.tilted_prior.beta

        # Amortize the (expensive) reference: recompute the weighted batch every
        # reference_refresh_every steps and reuse the cached one in between.
        # Forced to refresh every step under reparam — the pathwise graph through
        # batch.X is consumed by the first backward and cannot be reused.
        is_reparam = getattr(base, "reparam", False)
        refresh = 1 if is_reparam else max(1, self.tilt_cfg.reference_refresh_every)
        refreshed = self._cached_weighted is None or self._step_count % refresh == 0
        if refreshed:
            self._cached_weighted = self.tilted_prior.sample(batch_size, generator=generator)
        weighted = self._cached_weighted
        batch = weighted.batch
        weights = weighted.weights  # (B,), no grad
        excess = weighted.excess  # (B,), no grad

        # When beta_mode=="ess", solve beta from this batch's excess and store it
        # for the next step (one-step lag; beta is a slowly-adapted meta-parameter).
        if self.tilt_cfg.beta_mode == "ess":
            effective_beta = solve_beta_for_ess(excess, self.tilt_cfg.ess_target_frac)
            self.tilted_prior.beta = effective_beta

        # ESS fraction: (Σwᵢ)² / Σwᵢ² divided by B.
        # weights already sum to 1 (softmax), so unnormalized ESS = 1 / Σwᵢ².
        ess = float(1.0 / (weights**2).sum().item())
        ess_frac = ess / batch_size

        # Phase B: the batch carries grad to phi through X/y. The theta step treats
        # data as fixed, so use a detached batch — this both avoids polluting
        # phi.grad during the theta backward and keeps the SCM->phi graph intact for
        # the inner pathwise phi update below.
        is_reparam = getattr(base, "reparam", False)
        theta_batch = batch
        if is_reparam:
            from dataclasses import replace

            theta_batch = replace(batch, X=batch.X.detach(), y=batch.y.detach())

        # Outer step: update theta with IS-weighted loss.
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        logits = self.model.forward_train(theta_batch)  # (B, test_size, C)
        per_loss = self.loss_fn(logits, theta_batch)  # (B,)
        loss = reweight_loss(per_loss, weights)  # scalar
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self.optimizer.step()

        # Inner step: update phi via REINFORCE + guard penalties.
        kl_phi_val = 0.0
        mean_entropy_val = 0.0
        for _ in range(self.tilt_cfg.phi_steps_per_theta_step):
            # phi updates only on refresh steps: between refreshes the cached
            # log_probs are stale (phi has moved) and their graph is already
            # consumed, so a backward would fail. With reference_refresh_every>1,
            # phi therefore runs on a slower timescale than theta.
            if not refreshed:
                break
            try:
                from tabzz.priors.shaping import reinforce_grad

                log_probs = base.log_prob(batch)  # (B,) from phi

                if self.tilt_cfg.stop_grad:
                    # Default: use the pre-computed stop-grad excess from sampling.
                    phi_excess = excess
                else:
                    # Two-timescale variant: recompute excess with the now-updated
                    # theta so phi sees a fresh gradient signal.
                    self.model.eval()
                    with torch.no_grad():
                        fresh_logits = self.model.forward_train(batch)
                        fresh_per_loss = self.loss_fn(fresh_logits, batch)
                    self.model.train()
                    fresh_baseline = self.tilted_prior.baseline(batch).to(fresh_per_loss.device)
                    phi_excess = (fresh_per_loss - fresh_baseline).clamp(min=0.0)

                pseudo_loss = reinforce_grad(log_probs, phi_excess)
                # Negate: gradient descent on -pseudo_loss = gradient ascent on
                # E_phi[g_theta(D)], shifting the prior toward harder datasets.
                phi_loss = -pseudo_loss.mean()

                if self.guard_cfg is not None and self.phi_optimizer is not None:
                    if hasattr(base, "phi") and hasattr(base, "phi_0"):
                        penalty, kl = _guard_penalty(
                            base.phi, base.phi_0, self.guard_cfg, effective_beta
                        )
                        phi_loss = phi_loss + penalty
                        kl_phi_val = kl.item()
                        entropies = []
                        for key in base.phi:
                            if key.endswith("_logits"):
                                p = base.phi[key].softmax(dim=-1)
                                H = -(p * p.log().clamp(min=-20.0)).sum()
                                entropies.append(H.item())
                        mean_entropy_val = sum(entropies) / len(entropies) if entropies else 0.0

                if is_reparam:
                    # Phase B pathwise term: grad flows through the live grad-carrying
                    # batch (X/y -> SCM weights -> init_std/noise_std -> phi). This
                    # complements REINFORCE, which now covers only the non-reparam'd
                    # HPs (init_std/noise_std are excluded from log_prob). Ascent on
                    # E[excess] => add -mean to the descent objective. The baseline is
                    # a detached control variate (theta_batch is already detached).
                    self.model.eval()
                    live_logits = self.model.forward_train(batch)
                    live_loss = self.loss_fn(live_logits, batch)  # (B,), grad->phi
                    self.model.train()
                    live_base = (
                        self.tilted_prior.baseline(theta_batch).detach().to(live_loss.device)
                    )
                    pathwise_excess = (live_loss - live_base).clamp(min=0.0)
                    phi_loss = phi_loss + (-pathwise_excess.mean())

                phi_loss.backward()

                if self.phi_optimizer is not None:
                    self.phi_optimizer.step()
                    self.phi_optimizer.zero_grad(set_to_none=True)
                    if self.guard_cfg is not None and hasattr(base, "phi"):
                        from tabzz.priors.hp_guards import clamp_phi

                        clamp_phi(base.phi)

            except NotImplementedError:
                break

        self._step_count += 1
        return {
            "loss": loss.item(),
            "mean_excess": float(excess.mean().item()),
            "kl_phi": kl_phi_val,
            "mean_phi_entropy": mean_entropy_val,
            "beta": float(effective_beta),
            "ess_frac": float(ess_frac),
        }
