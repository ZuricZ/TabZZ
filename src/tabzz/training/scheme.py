from __future__ import annotations

import torch
import torch.nn as nn

from tabzz.config.base import TiltConfig
from tabzz.interfaces.loss import Loss
from tabzz.interfaces.model import Model
from tabzz.priors.tilted_prior import TiltedPrior
from tabzz.training.reweight import reweight_loss


class AlternatingScheme:
    """Alternating saddle-point optimization (Eq. 16, tab_gan_v2.tex).

    Outer step (theta): IS-weighted loss reduction on the tilted batch.
    Inner step (phi): REINFORCE update on prior parameters.
                      Silently skipped when prior.log_prob() raises
                      NotImplementedError (TabICLPrior does not expose
                      tractable HP log-probs yet).

    At equilibrium: prior has shifted mass onto learnable weak spots;
    model has absorbed them; g_theta approaches 0 on those datasets.
    """

    def __init__(
        self,
        model: Model,
        tilted_prior: TiltedPrior,
        loss_fn: Loss,
        optimizer: torch.optim.Optimizer,
        tilt_cfg: TiltConfig,
        grad_clip: float = 1.0,
    ) -> None:
        """Initializes AlternatingScheme.

        Args:
            model: In-context learning model (theta parameters).
            tilted_prior: TiltedPrior that samples IS-weighted batches.
            loss_fn: Loss function mapping logits + batch to per-dataset losses.
            optimizer: Optimizer for the theta (model) parameters.
            tilt_cfg: TiltConfig controlling beta and phi step count.
            grad_clip: Maximum gradient norm for theta update. Defaults to 1.0.
        """
        self.model = model
        self.tilted_prior = tilted_prior
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.tilt_cfg = tilt_cfg
        self.grad_clip = grad_clip
        self._step_count = 0

    def step(self, generator: torch.Generator) -> dict:
        """One alternating step: sample -> IS-weighted theta update -> optional phi update.

        Args:
            generator: PyTorch RNG for reproducible sampling.

        Returns:
            dict with keys:
                "loss" (float): IS-weighted NLL after the theta update.
                "mean_excess" (float): Mean g_theta across the batch.
        """
        # Sample tilted batch — computes SNIS weights via stop-grad forward.
        batch_size = self.tilted_prior.base._dataset.batch_size
        weighted = self.tilted_prior.sample(batch_size, generator=generator)
        batch = weighted.batch
        weights = weighted.weights   # (B,), no grad
        excess = weighted.excess     # (B,), no grad

        # Outer step: update theta with IS-weighted loss.
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        logits = self.model.forward_train(batch)          # (B, test_size, C)
        per_loss = self.loss_fn(logits, batch)            # (B,)
        loss = reweight_loss(per_loss, weights)           # scalar
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self.optimizer.step()

        # Inner step: update phi via REINFORCE (skip if log_prob unavailable).
        for _ in range(self.tilt_cfg.phi_steps_per_theta_step):
            try:
                from tabzz.priors.shaping import reinforce_grad

                log_probs = self.tilted_prior.base.log_prob(batch)  # (B,) from phi
                pseudo_loss = reinforce_grad(log_probs, excess)
                pseudo_loss.sum().backward()
                # Note: phi optimizer must be wired externally for inner step to
                # update prior parameters. Graceful no-op until TabICLPrior
                # exposes log_prob.
            except NotImplementedError:
                break

        self._step_count += 1
        return {
            "loss": loss.item(),
            "mean_excess": float(excess.mean().item()),
        }
