"""Pure-Python lr multiplier for warmup + cosine/WSD schedules.

No torch dependency: ``build_scheme`` wraps this in a
``torch.optim.lr_scheduler.LambdaLR`` (spec follow-up: warmup + cosine/WSD).
"""

import math

_SCHEDULES = ("constant", "cosine", "wsd")


def lr_multiplier(
    step: int,
    *,
    total: int,
    warmup: int,
    schedule: str,
    min_frac: float,
    decay_frac: float,
) -> float:
    """Compute the peak-lr fraction for one training step.

    Warmup lets AdamW's moment estimates settle before the released weights
    start moving: every non-constant schedule ramps linearly from ``1/warmup``
    to ``1.0`` over the first ``warmup`` steps. After warmup, annealing to a
    low (not necessarily zero) lr gives the best final eval.

    Args:
        step: Current step, 0-indexed.
        total: Total number of steps the schedule spans.
        warmup: Linear-warmup steps; ignored for "constant".
        schedule: "constant", "cosine" or "wsd".
        min_frac: Floor of the decay, as a fraction of the peak lr.
        decay_frac: WSD only — fraction of ``total`` spent in the final decay.

    Returns:
        A multiplier in ``[min_frac, 1.0]`` to scale the peak lr by. Steps at
        or past ``total`` clamp to ``min_frac`` (or ``1.0`` for "constant").

    Raises:
        ValueError: If ``schedule`` is not one of "constant", "cosine", "wsd".
    """
    if schedule not in _SCHEDULES:
        raise ValueError(f"lr_schedule={schedule!r}; allowed: {_SCHEDULES}")
    if schedule == "constant":
        return 1.0
    if warmup > 0 and step < warmup:
        return (step + 1) / warmup
    if schedule == "cosine":
        remaining = max(total - warmup, 1)
        p = min(max((step - warmup) / remaining, 0.0), 1.0)
        return min_frac + (1.0 - min_frac) * 0.5 * (1.0 + math.cos(math.pi * p))
    # wsd: flat at 1.0 until the last decay_frac * total steps, then linear decay.
    decay_steps = max(decay_frac * total, 1e-9)
    decay_start = total - decay_steps
    if step < decay_start:
        return 1.0
    p = min(max((step - decay_start) / decay_steps, 0.0), 1.0)
    return 1.0 - (1.0 - min_frac) * p
