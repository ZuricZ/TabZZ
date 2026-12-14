"""Step loop around a TrainingScheme: validation, best-checkpoint selection, early stop, resume.

Validation uses a fixed list of batches drawn once from tasks the model never
trains on, so successive scores form a real curve. The best-scoring weights
(step 0 included, i.e. the starting model) are kept and restored at the end:
a run that only degrades returns its starting weights.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch

from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.interfaces.loss import Loss
from tabzz.utils.checkpoint import load_training_state, save_training_state


class Validator:
    """Mean per-dataset loss of a model on fixed batches, with no side effects.

    Args:
        loss_fn: Scoring rule returning per-dataset losses (B,).
        batches: Fixed validation batches.
    """

    def __init__(self, loss_fn: Loss, batches: list[SyntheticBatch]) -> None:
        self.loss_fn = loss_fn
        self.batches = batches

    def __call__(self, model) -> float:
        """Score ``model``; restores its train/eval mode afterwards."""
        was_training = model.module.training
        model.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for b in self.batches:
                per = self.loss_fn(model.forward_train(b), b)
                total += float(per.sum().item())
                count += per.numel()
        if was_training:
            model.train()
        return total / count


class EarlyStopper:
    """Track the best validation score; stop after ``patience`` checks without improvement.

    Args:
        patience: Validation checks without a new best before stopping (0 = never stop).
    """

    def __init__(self, patience: int = 0) -> None:
        self.patience = patience
        self.best = float("inf")
        self.best_step: int | None = None
        self.bad = 0

    def update(self, value: float, step: int) -> bool:
        """Record a score; returns True when it is a new best."""
        if value < self.best:
            self.best, self.best_step, self.bad = value, step, 0
            return True
        self.bad += 1
        return False

    @property
    def should_stop(self) -> bool:
        """True once ``patience`` consecutive checks failed to improve."""
        return self.patience > 0 and self.bad >= self.patience

    def state_dict(self) -> dict:
        """Best score, its step and the miss counter."""
        return {"best": self.best, "best_step": self.best_step, "bad": self.bad}

    def load_state_dict(self, state: dict) -> None:
        """Restore :meth:`state_dict` output."""
        self.best, self.best_step, self.bad = state["best"], state["best_step"], state["bad"]


@dataclass
class LoopResult:
    """Outcome of :func:`run_loop`.

    Attributes:
        finished: False when interrupted by ``stop`` (checkpointed, resumable).
        stopped_early: True when early stopping ended the run.
        last_step: Steps taken when the loop ended.
        best_step: Step whose weights the model now holds (None without validation).
        last_loss: Training loss of the final step.
    """

    finished: bool
    stopped_early: bool
    last_step: int
    best_step: int | None
    last_loss: float


def _weights(model) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.module.state_dict().items()}


def run_loop(
    scheme,
    generator: torch.Generator,
    max_steps: int,
    *,
    validator: Callable[[object], float] | None = None,
    val_every: int = 0,
    stopper: EarlyStopper | None = None,
    state_path: str | None = None,
    ckpt_every: int = 0,
    stop=None,
    log_every: int = 50,
    on_val: Callable[[int, float], None] | None = None,
    on_metrics: Callable[[int, dict], None] | None = None,
) -> LoopResult:
    """Train ``scheme`` for up to ``max_steps`` steps.

    Args:
        scheme: A TrainingScheme.
        generator: Data-stream generator passed to ``scheme.step``.
        max_steps: Step budget.
        validator: Scores the model (lower is better); None disables validation.
        val_every: Steps between validation checks (also checked at step 0 and at the end).
        stopper: Best/patience tracker (default: never stops).
        state_path: Resumable checkpoint file; resumes from it when it exists.
        ckpt_every: Steps between mid-run checkpoints (0 = only when ``stop`` is set).
        stop: Object with a bool ``set`` attribute (SIGTERM flag); checkpoint and return.
        log_every: Steps between running-mean training-loss log lines.
        on_val: Called with (step, score) after each validation.
        on_metrics: Called with (step, metrics) after each training step.

    Returns:
        LoopResult. With validation, the model holds the best-scoring weights.
    """
    validate = validator is not None and val_every > 0
    stopper = stopper if stopper is not None else EarlyStopper(0)
    best_weights: dict[str, torch.Tensor] | None = None
    start = 0
    if state_path is not None and Path(state_path).exists():
        info = load_training_state(state_path, scheme, generator)
        start = info["step"]
        extra = info.get("extra") or {}
        if "stopper" in extra:
            stopper.load_state_dict(extra["stopper"])
            best_weights = extra["best_weights"]
        print(f"  resumed from {state_path} at step {start}", flush=True)

    def check(step: int) -> None:
        nonlocal best_weights
        value = validator(scheme.model)
        if stopper.update(value, step):
            best_weights = _weights(scheme.model)
        print(
            f"  val step={step:5d}  val_loss={value:.5f}  best={stopper.best:.5f}"
            f"@{stopper.best_step}",
            flush=True,
        )
        if on_val is not None:
            on_val(step, value)

    if validate and start == 0:
        check(0)

    metrics: dict = {"loss": float("nan")}
    window: list[float] = []
    last_saved, done, stopped_early = start, start, False
    for step in range(start, max_steps):
        metrics = scheme.step(generator)
        done = step + 1
        window.append(metrics["loss"])
        if on_metrics is not None:
            on_metrics(done, metrics)
        if log_every and done % log_every == 0:
            print(
                f"  step={done:5d}  train_loss(mean of {len(window)})="
                f"{sum(window) / len(window):.5f}  lr={metrics['lr']:.3g}",
                flush=True,
            )
            window = []
        if validate and (done % val_every == 0 or done == max_steps):
            check(done)
            if stopper.should_stop:
                stopped_early = True
                break
        stopping = stop is not None and stop.set
        due = ckpt_every > 0 and done - last_saved >= ckpt_every
        if state_path is not None and (due or stopping) and done < max_steps:
            if scheme.at_refresh_boundary:
                extra = (
                    {"stopper": stopper.state_dict(), "best_weights": best_weights}
                    if validate
                    else None
                )
                save_training_state(state_path, scheme, generator, extra=extra)
                last_saved = done
                print(f"  checkpoint: step {done} -> {state_path}", flush=True)
                if stopping:
                    return LoopResult(False, False, done, stopper.best_step, metrics["loss"])

    if validate and best_weights is not None:
        scheme.model.module.load_state_dict(best_weights)
        print(
            f"  restored best weights from step {stopper.best_step} "
            f"(val_loss={stopper.best:.5f}){', early stop' if stopped_early else ''}",
            flush=True,
        )
    return LoopResult(
        True, stopped_early, done, stopper.best_step if validate else None, metrics["loss"]
    )
