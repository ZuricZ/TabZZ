"""Assemble a TrainingScheme from a SchemeConfig (spec F0)."""

import torch

from tabzz.config.base import LearnableHPConfig, SchemeConfig
from tabzz.interfaces.loss import Loss
from tabzz.interfaces.prior import Prior
from tabzz.priors.rewards import RawLossReward, RegretReward
from tabzz.training.lr_schedule import lr_multiplier
from tabzz.training.scheme.adversaries import (
    FamilyMixtureAdversary,
    NoAdversary,
    ReinforceHPAdversary,
    ReweightAdversary,
)
from tabzz.training.scheme.anchors import DistillAnchor, L2SPAnchor
from tabzz.training.scheme.unified import TrainingScheme


def build_scheme(
    cfg: SchemeConfig,
    *,
    model,
    prior: Prior,
    loss_fn: Loss,
    baseline,
    lr: float,
    grad_clip: float = 1.0,
    learnable_hp_cfg: LearnableHPConfig | None = None,
    max_steps: int | None = None,
    lr_schedule: str = "constant",
    warmup_steps: int = 0,
    min_lr_frac: float = 0.0,
    decay_frac: float = 0.2,
) -> TrainingScheme:
    """Build reward, adversary, anchor and optimizer, then the scheme.

    Args:
        cfg: Scheme settings.
        model: The ICL model.
        prior: The prior the adversary controls.
        loss_fn: Training scoring rule.
        baseline: Reference floor; None selects RawLossReward. When
            ``baseline.metric == "rmse"`` (the heuristic RMSE-regret ablation),
            the reward scores the model side with ``RMSEMetric`` instead of
            ``loss_fn`` — training still backprops ``loss_fn`` (CRPS).
        lr: θ learning rate.
        grad_clip: θ gradient clip norm.
        learnable_hp_cfg: Required for adversary="reshape_hp".
        max_steps: Total θ steps the lr schedule spans. Required when
            ``lr_schedule != "constant"``.
        lr_schedule: "constant" | "cosine" | "wsd" (see ``lr_multiplier``).
        warmup_steps: Linear-warmup steps; only applies when
            ``lr_schedule != "constant"``.
        min_lr_frac: Floor of the decay, as a fraction of ``lr``.
        decay_frac: WSD only — fraction of ``max_steps`` spent in the decay.

    Returns:
        A ready TrainingScheme.

    Raises:
        ValueError: On an adversary/prior mismatch, or a non-constant
            ``lr_schedule`` without ``max_steps``.
    """
    if baseline is None:
        reward = RawLossReward(loss_fn)
    else:
        scorer = loss_fn
        if getattr(baseline, "metric", "crps") == "rmse":
            from tabzz.losses.rmse import RMSEMetric

            scorer = RMSEMetric(num_quantiles=getattr(loss_fn, "num_quantiles", 999))
        reward = RegretReward(scorer, baseline)
    if cfg.adversary == "none":
        adversary = NoAdversary(prior)
    elif cfg.adversary == "reweight":
        adversary = ReweightAdversary(prior)
    elif cfg.adversary == "reshape_hp":
        if learnable_hp_cfg is None or not hasattr(prior, "phi"):
            raise ValueError("adversary='reshape_hp' needs a LearnableHPPrior and learnable_hp_cfg")
        phi_opt = torch.optim.Adam(prior.parameters(), lr=learnable_hp_cfg.phi_lr, weight_decay=0.0)
        adversary = ReinforceHPAdversary(prior, phi_opt, learnable_hp_cfg)
    else:
        from tabzz.priors.family_mixture import FamilyMixturePrior

        if not isinstance(prior, FamilyMixturePrior):
            raise ValueError("adversary='reshape_family' needs a FamilyMixturePrior")
        adversary = FamilyMixtureAdversary(
            prior, ema=cfg.family_ema, ess_target_frac=cfg.ess_target_frac, beta_max=cfg.beta_max
        )
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=lr, weight_decay=0.0)
    scheduler = None
    if lr_schedule != "constant":
        if max_steps is None:
            raise ValueError(f"lr_schedule={lr_schedule!r} needs max_steps")
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda s: lr_multiplier(
                s,
                total=max_steps,
                warmup=warmup_steps,
                schedule=lr_schedule,
                min_frac=min_lr_frac,
                decay_frac=decay_frac,
            ),
        )
    anchor = None
    if cfg.anchor == "l2sp":
        anchor = L2SPAnchor(model, cfg.gamma)
    elif cfg.anchor == "distill":
        anchor = DistillAnchor(model, cfg.gamma)
    return TrainingScheme(
        model,
        adversary,
        reward,
        loss_fn,
        optimizer,
        cfg,
        anchor=anchor,
        grad_clip=grad_clip,
        scheduler=scheduler,
    )
