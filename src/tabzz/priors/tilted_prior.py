from dataclasses import dataclass

import torch
from torch import Tensor

from tabzz.interfaces.prior import Prior
from tabzz.interfaces.model import Model
from tabzz.interfaces.loss import Loss
from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.interfaces.scoring import ScoringRule
from tabzz.priors.baselines import Baseline
from tabzz.priors.tilt import snis_weights


@dataclass
class WeightedBatch:
    """SyntheticBatch annotated with SNIS IS weights.

    Attributes:
        batch: The underlying SyntheticBatch of synthetic datasets.
        weights: (B,) softmax weights w_i = exp(beta*g_i) / Z.
        excess: (B,) g_theta(D_i) = l_theta(D_i) - l_star(D_i), clamped >= 0.
    """

    batch: SyntheticBatch
    weights: Tensor  # (B,)
    excess: Tensor   # (B,)


class TiltedPrior(Prior):
    """Decorator: wraps a base Prior with IS-tilt (Eq. 9-11, tab_gan_v2.tex).

    On each sample() call:
      1. Draw a batch from the base prior.
      2. Compute per-dataset model loss l_theta(D_i) via a stop-grad forward pass.
      3. Compute baseline l_star(D_i) via the Baseline estimator.
      4. Compute excess g_theta(D_i) = l_theta(D_i) - l_star(D_i), clamped >= 0.
      5. Return SNIS weights w_i = softmax(beta * g_i).

    Collapse safeguard: pure-noise datasets have small g_theta (model is near-
    optimal given the noise floor) and receive small weight (Remark 2 in paper).
    The KL anchor to phi_0 is enforced by keeping beta fixed.
    """

    def __init__(
        self,
        base: Prior,
        model: Model,
        baseline: Baseline,
        loss_fn: Loss,
        beta: float = 1.0,
    ) -> None:
        """Initializes TiltedPrior.

        Args:
            base: Base prior p_phi(D) used to draw dataset batches.
            model: In-context learning model providing l_theta(D).
            baseline: Estimator providing l_star(D) (attainable loss floor).
            loss_fn: Loss function mapping logits + batch to per-dataset losses.
            beta: Inverse temperature >= 0. Dual to KL budget epsilon.
                beta=0 recovers uniform (plain training). Defaults to 1.0.
        """
        if getattr(baseline, "requires_proper_loss", False):
            if not (isinstance(loss_fn, ScoringRule) and loss_fn.is_strictly_proper):
                raise TypeError(
                    f"{type(baseline).__name__} requires a strictly proper scoring "
                    f"rule as loss_fn (D1×D2 composability contract). "
                    f"Got {type(loss_fn).__name__}. "
                    "Use CRPSLoss, or switch to ProgressBaseline for non-proper losses."
                )
        self.base = base
        self.model = model
        self.baseline = baseline
        self.loss_fn = loss_fn
        self.beta = beta

    def sample(self, batch_size: int, *, generator: torch.Generator) -> WeightedBatch:
        """Sample a batch of datasets annotated with SNIS IS weights.

        Args:
            batch_size: Number of datasets to sample.
            generator: PyTorch random number generator for reproducibility.

        Returns:
            A WeightedBatch containing the raw SyntheticBatch, SNIS weights
            of shape (B,) summing to 1, and excess losses of shape (B,).
        """
        batch = self.base.sample(batch_size, generator=generator)

        # l_theta and l_star are stop-grad by design. Under Phase B the base prior
        # returns a grad-carrying batch (X/y attached to phi); use a detached view
        # internally so baselines that go through numpy don't error, while the
        # grad-carrying batch is still returned for the scheme's pathwise phi step.
        eval_batch = batch
        if batch.X.requires_grad or batch.y.requires_grad:
            from dataclasses import replace
            eval_batch = replace(batch, X=batch.X.detach(), y=batch.y.detach())

        # Stop-grad forward: compute l_theta without touching the training graph.
        # Save and restore the underlying nn.Module's training flag.
        was_training = self.model.module.training
        self.model.eval()
        with torch.no_grad():
            logits = self.model.forward_train(eval_batch)       # (B, test_size, C)
            per_dataset_loss = self.loss_fn(logits, eval_batch) # (B,)
        if was_training:
            self.model.train()

        # Baseline l_star — no gradient.
        baseline_vals = self.baseline(eval_batch).to(per_dataset_loss.device)  # (B,)

        # Excess: clamp >= 0 (model cannot be better than the floor by definition).
        excess = (per_dataset_loss - baseline_vals).clamp(min=0.0)        # (B,)

        weights = snis_weights(excess, self.beta)                          # (B,)
        return WeightedBatch(batch=batch, weights=weights, excess=excess)
