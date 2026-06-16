import torch
import torch.nn as nn

from tabzz.config.base import TiltConfig, LearnableHPConfig
from tabzz.interfaces.loss import Loss
from tabzz.interfaces.model import Model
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

        # When beta_mode=="ess", solve beta on a probe batch to hit target ESS,
        # then update tilted_prior.beta before sampling the training batch.
        if self.tilt_cfg.beta_mode == "ess":
            probe = self.tilted_prior.base.sample(batch_size, generator=generator)
            was_training = self.tilted_prior.model.module.training
            self.tilted_prior.model.eval()
            with torch.no_grad():
                probe_logits = self.tilted_prior.model.forward_train(probe)
                probe_per_loss = self.tilted_prior.loss_fn(probe_logits, probe)
            if was_training:
                self.tilted_prior.model.train()
            probe_baseline = self.tilted_prior.baseline(probe).to(probe_per_loss.device)
            probe_excess = (probe_per_loss - probe_baseline).clamp(min=0.0)
            effective_beta = solve_beta_for_ess(
                probe_excess, self.tilt_cfg.ess_target_frac
            )
            self.tilted_prior.beta = effective_beta
        else:
            effective_beta = self.tilted_prior.beta

        weighted = self.tilted_prior.sample(batch_size, generator=generator)
        batch = weighted.batch
        weights = weighted.weights   # (B,), no grad
        excess = weighted.excess     # (B,), no grad

        # ESS fraction: (Σwᵢ)² / Σwᵢ² divided by B.
        # weights already sum to 1 (softmax), so unnormalized ESS = 1 / Σwᵢ².
        ess = float(1.0 / (weights ** 2).sum().item())
        ess_frac = ess / batch_size

        # Outer step: update theta with IS-weighted loss.
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        logits = self.model.forward_train(batch)          # (B, test_size, C)
        per_loss = self.loss_fn(logits, batch)            # (B,)
        loss = reweight_loss(per_loss, weights)           # scalar
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self.optimizer.step()

        # Inner step: update phi via REINFORCE + guard penalties.
        kl_phi_val = 0.0
        mean_entropy_val = 0.0
        for _ in range(self.tilt_cfg.phi_steps_per_theta_step):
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
