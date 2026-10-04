"""Running-normalizer tilt weights and the PSIS Pareto-k̂ diagnostic.

Implements docs/design/2026-09-28-tilt-normalizer-decision.md: instead of normalizing
exp(βg) inside each batch (per-batch SNIS caps any up-weight at ×B and re-solves β every
step), β is fixed once and the normalizer Ẑ is a moving average of the batch mean of
exp(βg). Weights are w_i = exp(βg_i) / (B·Ẑ), so they average 1/B and the scheme's
weighted sum stays on the scale of a plain mean.
"""

import math
from collections import deque

import numpy as np
import torch
from torch import Tensor

from tabzz.priors.tilt import solve_beta_for_ess


class RunningNormalizer:
    """Fixed-β tilt weights with an EMA normalizer kept in log space.

    When ``cap`` > 0 the cap is applied as truncated importance sampling
    *before* the normalizer update, not just on the returned weights: each
    batch's unnormalized log-weight ``β·g`` is clamped to ``log_z_prev +
    log(cap)`` — i.e. to ``cap`` times the previous Ẑ — before it feeds the
    EMA. Capping only the output weights (the old behaviour) left the batch
    mean used to update Ẑ unbounded, so one heavy-tailed batch could jump Ẑ
    by orders of magnitude and starve every subsequent batch's weights for
    the rest of the EMA window. Truncating first bounds a single batch's
    effect on Ẑ to at most a factor ``(1 − a + a·cap)``, where ``a =
    1/window``. The k̂ diagnostic window (:attr:`recent`) still stores the
    raw, untruncated ``β·g`` — it must see the true tail to be useful.

    Args:
        beta: Fixed inverse temperature.
        log_z: Initial log Ẑ (from the calibration pool).
        window: EMA horizon in batches; the newest batch mean gets weight 1/window.
        cap: Cap each weight at ``cap``/B, i.e. ``cap`` times the uniform weight (0 = off).
        khat_window: Number of recent log-weights kept for :meth:`khat`.

    Raises:
        ValueError: If ``window`` < 1 or ``cap`` < 0.
    """

    def __init__(
        self,
        beta: float,
        log_z: float,
        window: int = 64,
        cap: float = 0.0,
        khat_window: int = 1024,
    ) -> None:
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        if cap < 0:
            raise ValueError(f"cap must be >= 0, got {cap}")
        self.beta = float(beta)
        self.log_z = float(log_z)
        self.window = int(window)
        self.cap = float(cap)
        self.recent: deque[float] = deque(maxlen=khat_window)
        self.last_cap_frac = 0.0

    def weights(self, g: Tensor) -> Tensor:
        """Update Ẑ with this batch, then return its weights.

        Args:
            g: (B,) rewards (0 for invalid datasets), no gradient needed.

        Returns:
            (B,) float32 weights on ``g``'s device, no gradient, averaging about
            1/B over batches.

        Raises:
            ValueError: If any value of ``beta * g`` is not finite — a bad reward must
                not silently corrupt the running log_z.
        """
        lu = self.beta * g.detach().double().cpu()
        if not torch.isfinite(lu).all():
            raise ValueError("non-finite reward in running-normalizer update")
        b = lu.numel()
        log_z_prev = self.log_z
        if self.cap > 0:
            threshold = log_z_prev + math.log(self.cap)
            capped = lu > threshold
            self.last_cap_frac = float(capped.double().mean())
            lu_c = torch.clamp(lu, max=threshold)
        else:
            lu_c = lu
        log_m = float(torch.logsumexp(lu_c, 0)) - math.log(b)
        if self.window == 1:
            self.log_z = log_m
        else:
            a = 1.0 / self.window
            self.log_z = float(
                np.logaddexp(math.log1p(-a) + log_z_prev, math.log(a) + log_m)
            )
        w = torch.exp(lu_c - self.log_z) / b
        if self.cap > 0:
            w = torch.clamp(w, max=self.cap / b)
        self.recent.extend(lu.tolist())
        return w.float().to(g.device)

    def khat(self) -> float:
        """Pareto-k̂ of the recent log-weights (see :func:`pareto_khat`)."""
        return pareto_khat(torch.tensor(list(self.recent), dtype=torch.float64))

    def state_dict(self) -> dict:
        """β, log Ẑ, settings and the k̂ window."""
        return {
            "beta": self.beta,
            "log_z": self.log_z,
            "window": self.window,
            "cap": self.cap,
            "recent": list(self.recent),
            "khat_window": self.recent.maxlen,
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore :meth:`state_dict` output.

        Args:
            state: Output of :meth:`state_dict`.
        """
        self.beta = float(state["beta"])
        self.log_z = float(state["log_z"])
        self.window = int(state["window"])
        self.cap = float(state["cap"])
        self.recent = deque(state["recent"], maxlen=state["khat_window"])


def calibrate_beta(
    g_pool: Tensor, ess_target_frac: float, beta_max: float = 1e4
) -> tuple[float, float]:
    """Fixed β for a pool of rewards, and the matching initial log Ẑ.

    Args:
        g_pool: (N,) rewards of the calibration pool.
        ess_target_frac: Target ESS / N of the pool's softmax weights.
        beta_max: Cap for the β solver.

    Returns:
        (β, log Ẑ₀) with Ẑ₀ the pool mean of exp(βg).
    """
    g = g_pool.detach().double()
    beta = solve_beta_for_ess(g, ess_target_frac, beta_max=beta_max)
    log_z = float(torch.logsumexp(beta * g, 0)) - math.log(g.numel())
    return float(beta), log_z


def pareto_khat(log_w: Tensor) -> float:
    """PSIS Pareto shape k̂ of importance weights (Vehtari et al., 2024).

    Fits a generalized Pareto distribution to the exceedances of the M = min(0.2·S, 3·√S)
    largest weights over the next-largest one. k̂ < 0.7 means the weights' tail is light
    enough for reliable estimates; k̂ > 0.7 means the tilt asks for more than the prior covers.

    Args:
        log_w: (S,) log importance weights.

    Returns:
        k̂, NaN for fewer than 20 weights, 0.0 for a flat tail.
    """
    from scipy.stats import genpareto

    lw = np.sort(np.asarray(log_w, dtype=np.float64))
    s = lw.size
    m = int(min(0.2 * s, 3 * math.sqrt(s)))
    if s < 20 or m < 5:
        return float("nan")
    w = np.exp(lw - lw[-1])
    exc = w[-m:] - w[-m - 1]
    if not np.any(exc > 0):
        return 0.0
    k, _, _ = genpareto.fit(exc, floc=0)
    return float(k)
