"""Assemble a TrainingScheme from a SchemeConfig (spec F0)."""

import torch

from tabzz.config.base import LearnableHPConfig, SchemeConfig
from tabzz.interfaces.loss import Loss
from tabzz.interfaces.prior import Prior
from tabzz.priors.rewards import RawLossReward, RegretReward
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

    Returns:
        A ready TrainingScheme.

    Raises:
        ValueError: On an adversary/prior mismatch.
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
    anchor = None
    if cfg.anchor == "l2sp":
        anchor = L2SPAnchor(model, cfg.gamma)
    elif cfg.anchor == "distill":
        anchor = DistillAnchor(model, cfg.gamma)
    return TrainingScheme(
        model, adversary, reward, loss_fn, optimizer, cfg, anchor=anchor, grad_clip=grad_clip
    )
