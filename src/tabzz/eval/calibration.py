"""Calibration of predicted quantiles: central-interval coverage and the PIT histogram."""

import torch
from torch import Tensor


def calibration_stats(q: Tensor, y: Tensor, tau: Tensor, n_bins: int = 10) -> dict:
    """Coverage of the central 50/80/95% intervals and a PIT histogram.

    Args:
        q: (n, m) predicted quantiles at levels ``tau``, non-decreasing along m.
        y: (n,) targets.
        tau: (m,) quantile levels in (0, 1).
        n_bins: PIT histogram bins over [0, 1].

    Returns:
        Dict with ``cov50``, ``cov80``, ``cov95`` (fraction of targets inside the central
        interval) and ``pit_hist`` (bin fractions, ";"-joined). The PIT is the share of
        quantiles at or below the target.
    """
    tau = tau.to(q.device)
    out: dict = {}
    for c in (0.5, 0.8, 0.95):
        lo = int(torch.argmin((tau - (1 - c) / 2).abs()))
        hi = int(torch.argmin((tau - (1 + c) / 2).abs()))
        inside = (y >= q[:, lo]) & (y <= q[:, hi])
        out[f"cov{round(c * 100)}"] = float(inside.float().mean())
    pit = (q <= y.unsqueeze(-1)).float().mean(dim=-1)
    hist = torch.histc(pit, bins=n_bins, min=0.0, max=1.0) / max(1, pit.numel())
    out["pit_hist"] = ";".join(f"{v:.4f}" for v in hist.tolist())
    return out
