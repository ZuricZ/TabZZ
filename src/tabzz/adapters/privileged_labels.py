import random

import torch
from torch import Tensor

# vendored TabICL types reached only here (Adapter seam).
from tabicl.prior._mlp_scm import MLPSCM
from tabicl.prior._reg2cls import torch_nanstd


def _run_layers(scm: MLPSCM, causes: Tensor) -> list[Tensor]:
    """Run MLPSCM's layer stack on fixed causes, returning forward()'s `outputs[2:]`.

    Mirrors MLPSCM.forward: the first two entries (causes and the first bare
    Linear output) are dropped. GaussianNoise inside each layer draws fresh noise
    on every call, so repeated calls with the same `causes` vary only the noise.

    Args:
        scm: The MLPSCM instance (its `.layers` are read, never mutated).
        causes: Fixed causes tensor of shape (seq_len, num_causes).

    Returns:
        List of per-layer output tensors, matching `forward()`'s `outputs[2:]`.
    """
    outs = [causes]
    h = causes
    for layer in scm.layers:
        h = layer(h)
        outs.append(h)
    return outs[2:]


def mlp_signal_labels(
    scm: MLPSCM, M: int, causes: Tensor | None = None
) -> tuple[Tensor, Tensor, Tensor]:
    """Extract (X_raw, y_raw, f_raw) from one MLPSCM with fixed causes/indices.

    Replicates MLPSCM.handle_outputs' index selection ONCE, takes the actual
    dataset from the first noise draw, and Monte-Carlo-averages the y-node over
    `M` fresh noise draws (at the fixed causes and indices) to estimate
    f_τ = E_ε[G(causes, ε)] per row. Everything is RAW (pre-Reg2Cls) space.

    Args:
        scm: An un-run MLPSCM (built but `forward()` not yet called).
        M: Number of noise-MC draws for the f_τ mean (>= 1).
        causes: Optional pre-sampled causes of shape (seq_len, num_causes). When
            provided, the mechanism's root causes are held fixed and only the
            per-layer noise varies across the M draws — required for reproducible
            labels and to isolate noise in tests. When None, causes are sampled
            from `scm.xsampler`.

    Returns:
        X_raw: (seq_len, num_features) features of the actual (first) draw.
        y_raw: (seq_len,) target of the actual draw (one noise realization).
        f_raw: (seq_len,) MC-mean noiseless signal at the fixed causes.
    """
    if causes is None:
        causes = scm.xsampler.sample()  # (T, num_causes) — fixed for all M draws

    if scm.is_causal:
        outs0 = _run_layers(scm, causes)
        flat0 = torch.cat(outs0, dim=-1)
        width = flat0.shape[-1]
        # Index selection — mirrors MLPSCM.handle_outputs, computed ONCE.
        if scm.in_clique:
            start = random.randint(0, width - scm.num_outputs - scm.num_features)
            random_perm = start + torch.randperm(
                scm.num_outputs + scm.num_features, device=causes.device
            )
        else:
            random_perm = torch.randperm(width - 1, device=causes.device)
        indices_X = random_perm[scm.num_outputs : scm.num_outputs + scm.num_features]
        if scm.y_is_effect:
            indices_y = list(range(-scm.num_outputs, 0))
        else:
            indices_y = random_perm[: scm.num_outputs]
        if scm.sort_features:
            indices_X, _ = torch.sort(indices_X)

        X_raw = flat0[:, indices_X]
        y_samples = [flat0[:, indices_y]]
        for _ in range(max(0, M - 1)):
            flat = torch.cat(_run_layers(scm, causes), dim=-1)
            y_samples.append(flat[:, indices_y])
    else:
        # Non-causal: X = causes, y = final output layer.
        outs0 = _run_layers(scm, causes)
        X_raw = causes
        y_samples = [outs0[-1]]
        for _ in range(max(0, M - 1)):
            y_samples.append(_run_layers(scm, causes)[-1])

    y_raw = y_samples[0]
    f_raw = torch.stack(y_samples, dim=0).mean(dim=0)
    if scm.num_outputs == 1:
        y_raw = y_raw.squeeze(-1)
        f_raw = f_raw.squeeze(-1)

    # Guard degenerate draws like MLPSCM.forward, but PER ROW (upstream zeros the
    # whole tensor if any element is non-finite). Per-row is intentional: it keeps
    # the finite rows usable as signal labels. X is zeroed wholesale only on the
    # non-finite rows' presence, matching upstream's X handling closely enough.
    bad = ~torch.isfinite(y_raw) | ~torch.isfinite(f_raw)
    if bad.any():
        X_raw = torch.nan_to_num(X_raw, nan=0.0, posinf=0.0, neginf=0.0)
        y_raw = torch.where(bad, torch.full_like(y_raw, -100.0), y_raw)
        f_raw = torch.where(bad, torch.full_like(f_raw, -100.0), f_raw)

    return X_raw.float(), y_raw.float(), f_raw.float()


def standardize_like_y(f_raw: Tensor, y_raw: Tensor, clip_value: float = 100.0) -> Tensor:
    """Apply Reg2Cls' per-dataset y-standardization affine to f_raw.

    Reg2Cls standardizes y by (y - nanmean(y)) / clip(nanstd(y, ddof=1), 1e-6),
    clipped to ±clip_value. f_τ must get the SAME affine (from y_raw's stats) so
    it lives in the model's standardized target space.

    Args:
        f_raw: (T,) raw-space signal labels.
        y_raw: (T,) raw-space targets (defines the affine).
        clip_value: Symmetric clip bound, matching Reg2Cls.standard_scaling.

    Returns:
        (T,) standardized signal labels f_signal aligned with the standardized y.
    """
    mean = torch.nanmean(y_raw)
    ddof = 1 if y_raw.shape[0] > 1 else 0
    std = torch_nanstd(y_raw.unsqueeze(-1), dim=0, ddof=ddof).squeeze(-1).clip(min=1e-6)
    return torch.clip((f_raw - mean) / std, min=-clip_value, max=clip_value)
