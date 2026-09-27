from dataclasses import dataclass, field

import torch
from torch import Tensor

from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.interfaces.loss import Loss
from tabzz.interfaces.model import Model
from tabzz.interfaces.prior import Prior
from tabzz.priors.rewards import RegretReward, Reward
from tabzz.priors.tilt import ess_fraction, snis_weights, solve_beta_for_ess
from tabzz.utils.batch_rows import split_query_rows


@dataclass
class WeightedBatch:
    """A sampled batch annotated with its tilt.

    Attributes:
        batch: The batch as sampled (may carry grad to prior params under pathwise).
        weights: (B,) SNIS weights summing to 1, no grad.
        excess: (B,) reward g (0 where invalid).
        loss_batch: Rows the θ loss is computed on (all rows unless cross-fitting).
        score_batch: Rows the reward was computed on.
        valid: (B,) bool mask of scorable datasets.
        beta: Inverse temperature used for ``weights``.
        beta_saturated: True if the ESS target was not reachable within beta_max.
        log_prob: (B,) log p_φ(D) captured right after sampling, or None.
        meta: Extra sampling info, e.g. {"family": name} under a family mixture.
        ref: (B,) reference score from the reward, or None.
    """

    batch: SyntheticBatch
    weights: Tensor
    excess: Tensor
    loss_batch: SyntheticBatch | None = None
    score_batch: SyntheticBatch | None = None
    valid: Tensor | None = None
    beta: float = 0.0
    beta_saturated: bool = False
    log_prob: Tensor | None = None
    meta: dict = field(default_factory=dict)
    ref: Tensor | None = None

    def __post_init__(self) -> None:
        if self.loss_batch is None:
            self.loss_batch = self.batch
        if self.score_batch is None:
            self.score_batch = self.batch
        if self.valid is None:
            self.valid = torch.ones_like(self.excess, dtype=torch.bool)


class TiltedPrior(Prior):
    """Decorator: wraps a base Prior with the SNIS tilt (paper, "Importance Sampling").

    On each sample() call: draw a batch from the base prior, capture its
    log-prob (if the prior has one), optionally split the query rows into
    score/loss halves (cross-fitting, audit F8), score the reward on the score
    half with a stop-grad forward, solve β from *this* batch's g when
    beta_mode == "ess" (audit F13), and return SNIS weights.

    ``TiltedPrior(base, model, baseline, loss_fn, beta)`` (legacy form) is
    shorthand for ``reward=RegretReward(loss_fn, baseline)``.

    Args:
        base: Base prior p_φ(D).
        model: ICL model providing ℓ_θ.
        baseline: Legacy — reference floor (with ``loss_fn``).
        loss_fn: Legacy — training scoring rule (with ``baseline``).
        beta: Fixed inverse temperature (used when beta_mode == "fixed").
        reward: The Reward strategy (preferred over baseline/loss_fn).
        beta_mode: "fixed" or "ess".
        ess_target_frac: Target ESS / B in ESS mode.
        beta_max: Cap for the ESS solver's bracket.
        cross_fit: Score and train on disjoint query rows.

    Raises:
        TypeError: If neither ``reward`` nor ``(baseline, loss_fn)`` is given.
    """

    def __init__(
        self,
        base: Prior,
        model: Model,
        baseline=None,
        loss_fn: Loss | None = None,
        beta: float = 1.0,
        *,
        reward: Reward | None = None,
        beta_mode: str = "fixed",
        ess_target_frac: float = 0.5,
        beta_max: float = 1e4,
        cross_fit: bool = False,
    ) -> None:
        if reward is None:
            if baseline is None or loss_fn is None:
                raise TypeError("TiltedPrior needs reward= or both baseline and loss_fn")
            reward = RegretReward(loss_fn, baseline)
        self.base = base
        self.model = model
        self.reward = reward
        self.baseline = baseline
        self.loss_fn = loss_fn
        self.beta = beta
        self.beta_mode = beta_mode
        self.ess_target_frac = ess_target_frac
        self.beta_max = beta_max
        self.cross_fit = cross_fit

    def sample(self, batch_size: int, *, generator: torch.Generator) -> WeightedBatch:
        """Sample a batch annotated with SNIS weights (see class docstring).

        Args:
            batch_size: Number of datasets.
            generator: Torch RNG (also drives the cross-fit row permutation).

        Returns:
            A WeightedBatch.
        """
        batch = self.base.sample(batch_size, generator=generator)
        try:
            log_prob = self.base.log_prob(batch)
        except NotImplementedError:
            log_prob = None
        meta = {"family": getattr(self.base, "last_family", None)}

        if self.cross_fit:
            score_batch, loss_batch = split_query_rows(batch, generator)
        else:
            score_batch = loss_batch = batch

        # Stop-grad scoring. Save/restore the underlying nn.Module's training
        # flag: TabICLModel is not itself an nn.Module (CLAUDE.md invariant).
        was_training = self.model.module.training
        self.model.eval()
        try:
            out = self.reward(self.model, score_batch)
        finally:
            if was_training:
                self.model.train()

        saturated = False
        if self.beta_mode == "ess":
            g_valid = out.g[out.valid]
            beta = solve_beta_for_ess(g_valid, self.ess_target_frac, beta_max=self.beta_max)
            self.beta = beta
            if g_valid.numel() >= 2 and float(g_valid.max() - g_valid.min()) >= 1e-12:
                saturated = ess_fraction(snis_weights(g_valid, beta)) > self.ess_target_frac + 0.05
        else:
            beta = self.beta
        weights = snis_weights(out.g, beta)
        return WeightedBatch(
            batch=batch,
            weights=weights,
            excess=out.g,
            loss_batch=loss_batch,
            score_batch=score_batch,
            valid=out.valid,
            beta=float(beta),
            beta_saturated=saturated,
            log_prob=log_prob,
            meta=meta,
            ref=out.ref,
        )
