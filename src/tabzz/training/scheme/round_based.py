"""Frozen-regret round-based scheme (D1 post-training, paper "Post-Training Collapse").

`RoundBasedScheme` is the post-training collapse of the general game: it caches
the regret (and SNIS weights) once per round under no_grad, then takes
`steps_per_round` IS-weighted θ-updates on that fixed batch with φ frozen. This
amortizes the expensive GBDT reference and removes the saddle-point instability.
"""

import torch
import torch.nn as nn

from tabzz.config.base import RoundConfig
from tabzz.interfaces.loss import Loss
from tabzz.interfaces.model import Model
from tabzz.priors.baselines import Baseline
from tabzz.priors.tilt import snis_weights, solve_beta_for_ess
from tabzz.priors.tilted_prior import TiltedPrior
from tabzz.training.reweight import reweight_loss


class RoundBasedScheme:
    """Frozen-regret round-based post-training scheme (paper, "Post-Training Collapse").

    Each round:
      1. Cache regret g_k = ℓ_θ(D) − ℓ★(D) for a full batch under no_grad.
      2. Compute SNIS weights w from g_k and beta (fixed for the round).
      3. Run steps_per_round IS-weighted θ-updates (no φ update — φ frozen).
      4. Optionally update beta via ESS targeting (from previous round's g).

    The distillation anchor γ·d_C²(Q_θ, Q_{θ0}) is not yet implemented; gamma>0
    raises. Run with gamma=0 (the default).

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
        regret_metric: Loss | None = None,
    ) -> None:
        """Initializes RoundBasedScheme.

        Args:
            model: TabICLModel (theta parameters).
            tilted_prior: TiltedPrior that samples batches (phi frozen — not updated).
            loss_fn: Loss function (ScoringRule, e.g. CRPSLoss). Used for the
                backprop objective (unchanged) and, by default, for the model
                side of the regret.
            reference_loss_fn: Baseline that gives ℓ★ per dataset.
            optimizer: Optimizer built from model.trainable_parameters(). For LoRA
                post-training, construct as:
                ``torch.optim.AdamW(model.trainable_parameters(), lr=cfg.lr)``
                This ensures only LoRA A/B matrices are updated, not frozen base weights.
            round_cfg: RoundConfig controlling rounds, beta, gamma, etc.
            grad_clip: Max gradient norm. Defaults to 1.0.
            regret_metric: Optional metric scoring the model side of the regret
                (must match the reference's metric). When None, the training
                loss_fn is used (CRPS regret). Pass RMSEMetric with a
                metric="rmse" reference to tilt on RMSE regret while still
                training on CRPS — the backprop objective always stays loss_fn.
        """
        self.model = model
        self.tilted_prior = tilted_prior
        self.loss_fn = loss_fn
        self.reference_loss_fn = reference_loss_fn
        self.optimizer = optimizer
        self.round_cfg = round_cfg
        self.grad_clip = grad_clip
        self.regret_metric = regret_metric or loss_fn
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
            # Regret uses regret_metric (defaults to loss_fn); the backprop
            # objective below always uses loss_fn (CRPS), so the reward metric
            # and the training loss can differ (e.g. RMSE regret + CRPS training).
            model_score = self.regret_metric(logits, raw_batch)
            ref_score = self.reference_loss_fn(raw_batch).to(model_score.device)
            g_k = (model_score - ref_score).clamp(min=0.0)

        # Solve beta if ESS mode; otherwise use the stored beta.
        if self.round_cfg.beta_mode == "ess":
            self.tilted_prior.beta = solve_beta_for_ess(g_k, self.round_cfg.ess_target_frac)
        effective_beta = self.tilted_prior.beta

        # Compute SNIS weights from cached g_k (constant for the round).
        weights = snis_weights(g_k, effective_beta)  # (B,), no grad

        ess = float(1.0 / (weights**2).sum().item())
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
            # Distillation anchor γ·d_C²(Q_θ, Q_{θ0}) (paper Eq. "final", Freeze 3).
            # Not yet implemented; fail loudly rather than silently training at γ=0.
            if self.round_cfg.gamma > 0.0:
                raise NotImplementedError(
                    "Distillation anchor (gamma>0) not implemented; run with gamma=0."
                )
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
