import torch
import torch.nn as nn

from tabzz.config.base import TiltConfig, LearnableHPConfig, RoundConfig
from tabzz.interfaces.loss import Loss
from tabzz.interfaces.model import Model
from tabzz.priors.baselines import Baseline
from tabzz.priors.tilt import snis_weights, solve_beta_for_ess
from tabzz.priors.tilted_prior import TiltedPrior
from tabzz.training.reweight import reweight_loss


class AlternatingScheme:
    """Alternating saddle-point optimization (Eq. 16, tab_gan_v2.tex).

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
        weights = weighted.weights   # (B,), no grad
        excess = weighted.excess     # (B,), no grad

        # When beta_mode=="ess", solve beta from this batch's excess and store it
        # for the next step (one-step lag; beta is a slowly-adapted meta-parameter).
        if self.tilt_cfg.beta_mode == "ess":
            effective_beta = solve_beta_for_ess(
                excess, self.tilt_cfg.ess_target_frac
            )
            self.tilted_prior.beta = effective_beta

        # ESS fraction: (Σwᵢ)² / Σwᵢ² divided by B.
        # weights already sum to 1 (softmax), so unnormalized ESS = 1 / Σwᵢ².
        ess = float(1.0 / (weights ** 2).sum().item())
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
        logits = self.model.forward_train(theta_batch)    # (B, test_size, C)
        per_loss = self.loss_fn(logits, theta_batch)      # (B,)
        loss = reweight_loss(per_loss, weights)           # scalar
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

                log_probs = base.log_prob(batch)                    # (B,) from phi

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
                    fresh_baseline = self.tilted_prior.baseline(batch).to(
                        fresh_per_loss.device
                    )
                    phi_excess = (fresh_per_loss - fresh_baseline).clamp(min=0.0)

                pseudo_loss = reinforce_grad(log_probs, phi_excess)
                # Negate: gradient descent on -pseudo_loss = gradient ascent on
                # E_phi[g_theta(D)], shifting the prior toward harder datasets.
                phi_loss = -pseudo_loss.sum()

                if self.guard_cfg is not None and self.phi_optimizer is not None:
                    from tabzz.priors.hp_guards import (
                        kl_from_init, entropy_floor, clamp_phi,
                    )
                    if hasattr(base, "phi") and hasattr(base, "phi_0"):
                        kl = kl_from_init(base.phi, base.phi_0)
                        ent = entropy_floor(base.phi, self.guard_cfg.min_entropy)
                        phi_loss = (
                            phi_loss
                            + self.guard_cfg.kl_weight * kl
                            + self.guard_cfg.entropy_weight * ent
                        )
                        kl_phi_val = kl.item()
                        # Mean entropy across discrete HPs
                        entropies = []
                        for key in base.phi:
                            if key.endswith("_logits"):
                                p = base.phi[key].softmax(dim=-1)
                                H = -(p * p.log().clamp(min=-20.0)).sum()
                                entropies.append(H.item())
                        mean_entropy_val = (
                            sum(entropies) / len(entropies) if entropies else 0.0
                        )

                if is_reparam:
                    # Phase B pathwise term: grad flows through the live grad-carrying
                    # batch (X/y -> SCM weights -> init_std/noise_std -> phi). This
                    # complements REINFORCE, which now covers only the non-reparam'd
                    # HPs (init_std/noise_std are excluded from log_prob). Ascent on
                    # E[excess] => add -mean to the descent objective. The baseline is
                    # a detached control variate (theta_batch is already detached).
                    self.model.eval()
                    live_logits = self.model.forward_train(batch)
                    live_loss = self.loss_fn(live_logits, batch)          # (B,), grad->phi
                    self.model.train()
                    live_base = self.tilted_prior.baseline(theta_batch).detach().to(
                        live_loss.device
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


class RoundBasedScheme:
    """Frozen-regret round-based post-training scheme (paper §6).

    Each round:
      1. Cache regret g_k = ℓ_θ(D) − ℓ★(D) for a full batch under no_grad.
      2. Compute SNIS weights w from g_k and beta (fixed for the round).
      3. Run steps_per_round IS-weighted θ-updates (no φ update — φ frozen).
      4. Optionally update beta via ESS targeting (from previous round's g).

    The distillation anchor d_C²(Q_θ, Q_{θ0}) is a stub (gamma=0 disables it).

    Args:
        model: TabICLModel (theta parameters).
        tilted_prior: TiltedPrior that samples batches (phi frozen — not updated).
        loss_fn: Loss function (ScoringRule, e.g. CRPSLoss).
        reference_loss_fn: Baseline that gives ℓ★ per dataset (e.g. RegretBaseline).
        optimizer: Optimizer built from model.trainable_parameters() — for LoRA
            post-training this contains only A/B matrices; for pre-training (lora_rank=0)
            it contains all parameters.
        round_cfg: RoundConfig controlling rounds, beta, gamma, etc.
        grad_clip: Max gradient norm. Defaults to 1.0.
    """

    def __init__(
        self,
        model: Model,
        tilted_prior: TiltedPrior,
        loss_fn: Loss,
        reference_loss_fn: Baseline,
        optimizer: torch.optim.Optimizer,
        round_cfg: RoundConfig,
        grad_clip: float = 1.0,
    ) -> None:
        """Initializes RoundBasedScheme.

        Args:
            model: TabICLModel (theta parameters).
            tilted_prior: TiltedPrior that samples batches (phi frozen — not updated).
            loss_fn: Loss function (ScoringRule, e.g. CRPSLoss).
            reference_loss_fn: Baseline that gives ℓ★ per dataset.
            optimizer: Optimizer built from model.trainable_parameters(). For LoRA
                post-training, construct as:
                ``torch.optim.AdamW(model.trainable_parameters(), lr=cfg.lr)``
                This ensures only LoRA A/B matrices are updated, not frozen base weights.
            round_cfg: RoundConfig controlling rounds, beta, gamma, etc.
            grad_clip: Max gradient norm. Defaults to 1.0.
        """
        self.model = model
        self.tilted_prior = tilted_prior
        self.loss_fn = loss_fn
        self.reference_loss_fn = reference_loss_fn
        self.optimizer = optimizer
        self.round_cfg = round_cfg
        self.grad_clip = grad_clip
        self.tilted_prior.beta = round_cfg.beta

    def run_round(self, generator: torch.Generator) -> dict:
        """Run one full round: cache regret → steps_per_round theta updates.

        Args:
            generator: PyTorch RNG for reproducible sampling.

        Returns:
            dict with keys:
                "loss" (float): Mean IS-weighted loss over steps in the round.
                "mean_excess" (float): Mean g_k across the cached batch.
                "beta" (float): Effective inverse temperature used this round.
                "ess_frac" (float): Effective sample size fraction ESS / B.
        """
        base = self.tilted_prior.base
        if hasattr(base, "batch_size"):
            batch_size = base.batch_size
        else:
            batch_size = base._dataset.batch_size

        # Step 1: cache g_k under no_grad.
        self.model.eval()
        with torch.no_grad():
            raw_batch = base.sample(batch_size, generator=generator)
            logits = self.model.forward_train(raw_batch)
            per_loss = self.loss_fn(logits, raw_batch)
            ref_score = self.reference_loss_fn(raw_batch).to(per_loss.device)
            g_k = (per_loss - ref_score).clamp(min=0.0)

        # Solve beta if ESS mode; otherwise use the stored beta.
        if self.round_cfg.beta_mode == "ess":
            self.tilted_prior.beta = solve_beta_for_ess(g_k, self.round_cfg.ess_target_frac)
        effective_beta = self.tilted_prior.beta

        # Compute SNIS weights from cached g_k (constant for the round).
        weights = snis_weights(g_k, effective_beta)  # (B,), no grad

        ess = float(1.0 / (weights ** 2).sum().item())
        ess_frac = ess / batch_size

        # Step 2: steps_per_round IS-weighted theta updates on the SAME cached
        # batch. The weights index this batch's datasets; resampling fresh batches
        # here would apply each frozen weight to an unrelated dataset (the slots
        # don't correspond), which is incoherent. Frozen regret = compute the
        # weights once, then take steps_per_round steps on that batch. Data
        # diversity comes across rounds (a fresh batch each round).
        self.model.train()
        step_losses = []
        for _ in range(self.round_cfg.steps_per_round):
            self.optimizer.zero_grad(set_to_none=True)
            step_logits = self.model.forward_train(raw_batch)
            step_per_loss = self.loss_fn(step_logits, raw_batch)
            loss = reweight_loss(step_per_loss, weights)
            # Distillation anchor (stub — gamma=0 disables).
            if self.round_cfg.gamma > 0.0:
                loss = loss  # placeholder; full impl in later phase
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()
            step_losses.append(loss.item())

        return {
            "loss": float(sum(step_losses) / len(step_losses)),
            "mean_excess": float(g_k.mean().item()),
            "beta": float(effective_beta),
            "ess_frac": float(ess_frac),
        }
