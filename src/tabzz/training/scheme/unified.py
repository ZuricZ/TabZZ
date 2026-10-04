"""One training loop for every D1 arm (spec F0).

Per step: if the queue of pre-scored batches is empty, sample
``reward_refresh_every`` fresh batches, score each with the current θ
(frozen snapshot) and run the adversary's refresh-time update. Then pop one
batch, take one θ step on its (detached) loss rows, and — for a pathwise
adversary — run the adversary on the graph-attached batch with θ frozen.
Each batch trains exactly once (audit F1).
"""

from contextlib import contextmanager

import torch
import torch.nn as nn

from tabzz.config.base import SchemeConfig
from tabzz.interfaces.loss import Loss
from tabzz.interfaces.prior import Prior
from tabzz.priors.rewards import Reward
from tabzz.priors.tilt import ess_fraction
from tabzz.priors.tilted_prior import TiltedPrior, WeightedBatch
from tabzz.training.reweight import reweight_loss
from tabzz.training.scheme.adversaries import Adversary, AdversaryContext
from tabzz.training.scheme.anchors import Anchor
from tabzz.utils.batch_rows import detach_batch


def _ess_frac_valid(weights: torch.Tensor, valid: torch.Tensor) -> float:
    """ESS fraction restricted to valid datasets (M2).

    ``ess_frac`` over the whole batch gives every invalid dataset's g=0 weight
    a share of the SNIS mass, which understates how concentrated the tilt is
    among the datasets that were actually scorable. Renormalizing the valid
    subset's weights before measuring ESS isolates that.

    Args:
        weights: (B,) SNIS weights summing to 1.
        valid: (B,) bool mask of scorable datasets.

    Returns:
        ess_fraction on the renormalized valid-only weights; equals
        ``ess_fraction(weights)`` when every dataset is valid, and 0.0 when
        none are.
    """
    w_valid = weights[valid]
    total = w_valid.sum()
    if float(total) <= 0.0:
        return 0.0
    return ess_fraction(w_valid / total)


def validate_combination(adversary: Adversary, reward: Reward, cfg: SchemeConfig) -> None:
    """Reject adversary/reward/config combinations that cannot work.

    Args:
        adversary: The adversary strategy.
        reward: The reward strategy.
        cfg: Scheme settings.

    Raises:
        ValueError: pathwise without a differentiable reward (generalizes audit
            F10), or reinforce on a prior without log_prob.
    """
    if adversary.mode == "pathwise" and not reward.differentiable:
        raise ValueError(
            f"{type(adversary).__name__} is pathwise but {type(reward).__name__} is not "
            "differentiable (GBDT/TabPFN regret has no gradient w.r.t. generated data). "
            "Use a differentiable reward (e.g. RawLossReward)."
        )
    if adversary.mode == "reinforce" and type(adversary.prior).log_prob is Prior.log_prob:
        raise ValueError(f"{type(adversary.prior).__name__} has no log_prob; REINFORCE needs one")


@contextmanager
def _frozen(params: list[nn.Parameter]):
    """Temporarily set requires_grad=False on ``params``."""
    flags = [p.requires_grad for p in params]
    for p in params:
        p.requires_grad = False
    try:
        yield
    finally:
        for p, f in zip(params, flags, strict=True):
            p.requires_grad = f


class TrainingScheme:
    """The unified D1 loop (see module docstring).

    Args:
        model: ICL model.
        adversary: Adversary strategy (owns the prior).
        reward: Reward strategy.
        loss_fn: Training scoring rule, (B,) unreduced.
        optimizer: θ optimizer over ``model.trainable_parameters()``.
        cfg: SchemeConfig.
        anchor: Optional anti-forgetting anchor.
        grad_clip: Max θ gradient norm.
        scheduler: Optional lr scheduler, stepped once per θ step right after
            ``optimizer.step()``.

    Raises:
        ValueError: From ``validate_combination``.
    """

    def __init__(
        self,
        model,
        adversary: Adversary,
        reward: Reward,
        loss_fn: Loss,
        optimizer: torch.optim.Optimizer,
        cfg: SchemeConfig,
        anchor: Anchor | None = None,
        grad_clip: float = 1.0,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    ) -> None:
        validate_combination(adversary, reward, cfg)
        self.model = model
        self.adversary = adversary
        self.reward = reward
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.cfg = cfg
        self.anchor = anchor
        self.grad_clip = grad_clip
        self.scheduler = scheduler
        tilt = adversary.within_batch_tilt
        self.tilted = TiltedPrior(
            adversary.prior,
            model,
            reward=reward,
            beta=cfg.beta if tilt else 0.0,
            beta_mode=cfg.beta_mode if tilt else "fixed",
            ess_target_frac=cfg.ess_target_frac,
            beta_max=cfg.beta_max,
            cross_fit=cfg.cross_fit,
            running_window=cfg.running_window,
            weight_cap=cfg.weight_cap,
            calib_batches=cfg.calib_batches,
            calib_seed=cfg.calib_seed,
        )
        self._theta_params = list(model.trainable_parameters())
        self._queue: list[WeightedBatch] = []
        self._last: WeightedBatch | None = None
        self._step = 0

    @property
    def at_refresh_boundary(self) -> bool:
        """True when no pre-scored batch is queued — the only point a checkpoint is exact.

        Mid-window, the queue holds batches scored by an earlier θ; they are not
        saved, so a checkpoint there could not resume the same trajectory.
        """
        return not self._queue

    def state_dict(self) -> dict:
        """Everything needed to resume this run at a refresh boundary.

        Returns:
            Dict of the step counter and the model, optimizer, scheduler,
            adversary, reward, anchor and tilt (β / running normalizer) states.

        Raises:
            RuntimeError: If called mid refresh window (see :attr:`at_refresh_boundary`).
        """
        if not self.at_refresh_boundary:
            raise RuntimeError(
                f"checkpoint requested at step {self._step} with {len(self._queue)} pre-scored "
                "batch(es) queued; save only at a refresh boundary"
            )
        return {
            "step": self._step,
            "model": self.model.module.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": None if self.scheduler is None else self.scheduler.state_dict(),
            "adversary": self.adversary.state_dict(),
            "reward": self.reward.state_dict(),
            "anchor": None if self.anchor is None else self.anchor.state_dict(),
            "tilt": self.tilted.state_dict(),
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore :meth:`state_dict` output into a freshly built scheme.

        Args:
            state: Output of :meth:`state_dict`. A missing ``"tilt"`` key (old
                checkpoints) leaves the scheme's tilt state at its freshly built
                default, so old checkpoints keep loading.
        """
        self.model.module.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        if self.scheduler is not None and state["scheduler"] is not None:
            self.scheduler.load_state_dict(state["scheduler"])
        self.adversary.load_state_dict(state["adversary"])
        self.reward.load_state_dict(state["reward"])
        if self.anchor is not None and state["anchor"] is not None:
            self.anchor.load_state_dict(state["anchor"])
        if state.get("tilt") is not None:
            self.tilted.load_state_dict(state["tilt"])
        self._step = int(state["step"])
        self._queue = []
        self._last = None

    @property
    def batch_size(self) -> int:
        """Datasets per batch, read from the controlled prior."""
        return int(self.adversary.prior.batch_size)

    def _refresh(self, generator: torch.Generator) -> dict:
        k = 1 if self.adversary.mode == "pathwise" else self.cfg.reward_refresh_every
        self._queue = [self.tilted.sample(self.batch_size, generator=generator) for _ in range(k)]
        if self.adversary.mode == "pathwise":
            return {}
        with _frozen(self._theta_params):
            ctx = AdversaryContext(self.model, self.reward, list(self._queue), self._step)
            return self.adversary.step(ctx)

    def _aggregate(self, per_loss: torch.Tensor, weights: torch.Tensor, generator: torch.Generator):
        if self.cfg.weighting == "resample":
            w = weights.detach().cpu().float()
            idx = torch.multinomial(w, per_loss.shape[0], replacement=True, generator=generator)
            return per_loss[idx.to(per_loss.device)].mean()
        return reweight_loss(per_loss, weights)

    def step(self, generator: torch.Generator) -> dict:
        """One θ step (plus refresh/adversary work when due).

        Args:
            generator: Torch RNG for sampling, cross-fitting and resampling.

        Returns:
            Metrics dict.
        """
        refreshed = not self._queue
        adv_metrics = self._refresh(generator) if refreshed else {}
        wb = self._queue.pop(0)
        self._last = wb

        theta_batch = detach_batch(wb.loss_batch)
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        per_loss = self.loss_fn(self.model.forward_train(theta_batch), theta_batch)
        loss = self._aggregate(per_loss, wb.weights, generator)
        total = loss
        anchor_val = 0.0
        if self.anchor is not None:
            pen = self.anchor.penalty(self.model, theta_batch)
            anchor_val = float(pen.item())
            total = total + pen
        total.backward()
        grad_norm = float(nn.utils.clip_grad_norm_(self._theta_params, self.grad_clip))
        lr_used = self.optimizer.param_groups[0]["lr"]
        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()
        self.reward.observe(float(per_loss.detach().mean().item()))

        if self.adversary.mode == "pathwise":
            with _frozen(self._theta_params):
                ctx = AdversaryContext(self.model, self.reward, [wb], self._step)
                adv_metrics = self.adversary.step(ctx)

        self._step += 1
        if self.cfg.adversary_reset_every and self._step % self.cfg.adversary_reset_every == 0:
            self.adversary.reset()
        refresh_anchor = (
            self.anchor is not None
            and self.cfg.anchor_refresh_every
            and self._step % self.cfg.anchor_refresh_every == 0
        )
        if refresh_anchor:
            self.anchor.refresh(self.model)

        metrics = {
            "loss": float(loss.item()),
            "mean_excess": float(wb.excess[wb.valid].mean().item()) if wb.valid.any() else 0.0,
            "beta": wb.beta,
            "beta_saturated": wb.beta_saturated,
            "ess_frac": ess_fraction(wb.weights),
            "ess_frac_valid": _ess_frac_valid(wb.weights, wb.valid),
            "valid_frac": float(wb.valid.float().mean().item()),
            "anchor": anchor_val,
            "refreshed": refreshed,
            "lr": lr_used,
            "grad_norm": grad_norm,
            "w_max": float(wb.weights.max() * wb.weights.numel()),
            **adv_metrics,
            **wb.diag,
        }
        if wb.ref is not None and wb.valid.any():
            # Is the tilt choosing high-regret datasets, or merely noisy ones (high ℓ★)?
            v = wb.valid
            w = wb.weights[v] / wb.weights[v].sum()
            metrics["ref_mean"] = float(wb.ref[v].mean().item())
            metrics["ref_w"] = float((w * wb.ref[v]).sum().item())
            metrics["g_w"] = float((w * wb.excess[v]).sum().item())
        return metrics
