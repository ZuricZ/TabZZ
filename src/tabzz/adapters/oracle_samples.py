"""Oracle draws for a synthetic dataset: the generator's own noise, re-drawn.

The cause-conditional oracle (design 2026-09-27, §3) is the law of y given the dataset's
root causes and generator. It is estimated by re-running every GaussianNoise layer with
the causes, weights, trees, lazily fitted scalers and column choice held fixed. Draw 0 is
the realized dataset (bit-identical to the upstream forward); draws 1..M are the oracle
ensemble, so they are independent of the realized y.
"""

import random

import numpy as np
import torch
import torch.nn as nn

# vendored TabICL types reached only here (Adapter seam).
from tabicl.prior._reg2cls import torch_nanstd
from tabicl.prior._tree_scm import TreeLayer
from torch import Tensor


class FitOnceTree(nn.Module):
    """TreeLayer that fits on its first call only; later calls just predict.

    Upstream ``TreeLayer.forward`` refits on random targets at every call, so re-running it
    would change the function, not only the noise. Accepts (T, d) or (D, T, d) inputs; the
    first call is the realized (T, d) pass, which is what the upstream forward fits on.

    Args:
        layer: The wrapped upstream TreeLayer.
    """

    def __init__(self, layer: TreeLayer) -> None:
        super().__init__()
        self.layer = layer
        self.n_fits = 0

    def forward(self, X: Tensor) -> Tensor:
        """Fit once (on draw 0), then predict every draw in one call.

        Args:
            X: (T, d) or (D, T, d) inputs.

        Returns:
            (T, out_dim) or (D, T, out_dim) outputs.
        """
        lead = X.shape[:-1]
        if self.n_fits == 0:
            fit_X = (X[0] if X.dim() == 3 else X).nan_to_num(0.0).cpu()
            y_fake = np.random.randn(fit_X.shape[0], self.layer.out_dim)
            self.layer.model.fit(fit_X, y_fake)
            self.n_fits += 1
        flat = X.reshape(-1, X.shape[-1]).nan_to_num(0.0).cpu()
        out = torch.tensor(
            self.layer.model.predict(flat), dtype=torch.float, device=self.layer.device
        )
        return out.reshape(*lead, self.layer.out_dim)


def wrap_trees_fit_once(scm: nn.Module) -> nn.Module:
    """Replace every TreeLayer in ``scm.layers`` with a FitOnceTree (no-op for MLPSCM).

    Args:
        scm: An un-run MLPSCM or TreeSCM.

    Returns:
        The same module, mutated in place.
    """
    for i, layer in enumerate(scm.layers):
        if isinstance(layer, TreeLayer):
            scm.layers[i] = FitOnceTree(layer)
        elif isinstance(layer, nn.Sequential):
            for j, sub in enumerate(layer):
                if isinstance(sub, TreeLayer):
                    layer[j] = FitOnceTree(sub)
    return scm


# Oracle draws run in chunks: RandomFunctionActivation materializes a (draws, T, H, 256)
# temporary, ~2.5 GB for 64 draws at T=512 if run in one pass.
ORACLE_CHUNK = 16


def _choose_columns(
    scm: nn.Module, causes: Tensor, outputs: list[Tensor]
) -> tuple[Tensor, Tensor, int]:
    """Upstream ``handle_outputs`` for one output, also returning y's flat column index.

    Consumes the Python/torch RNGs exactly as upstream does, so X and y are bit-identical.

    Args:
        scm: The SCM being sampled.
        causes: (T, num_causes) root causes.
        outputs: Per-layer (T, H) outputs after the first (linear-only) layer.

    Returns:
        X (T, num_features), y (T,), and y's column in ``torch.cat(outputs, -1)``.
    """
    if not scm.is_causal:
        width = sum(o.shape[-1] for o in outputs)
        return causes, outputs[-1][:, 0], width - 1
    flat = torch.cat(outputs, dim=-1)
    width = flat.shape[-1]
    n_out, n_feat = scm.num_outputs, scm.num_features
    if scm.in_clique:
        start = random.randint(0, width - n_out - n_feat)
        perm = start + torch.randperm(n_out + n_feat, device=scm.device)
    else:
        perm = torch.randperm(width - 1, device=scm.device)
    idx_x = perm[n_out : n_out + n_feat]
    idx_y = list(range(-n_out, 0)) if scm.y_is_effect else perm[:n_out]
    if scm.sort_features:
        idx_x, _ = torch.sort(idx_x)
    col_y = int(idx_y[0]) % width
    return flat[:, idx_x], flat[:, col_y], col_y


def _redraw_target(scm: nn.Module, h0: Tensor, col_y: int, n_draws: int) -> Tensor:
    """Re-run layers 1.. on ``n_draws`` copies of ``h0`` with fresh noise; read column ``col_y``.

    All lazily fitted state (StdScaleLayer, RandomScaleLayer, trees) was fitted by draw 0 with
    upstream shapes, so it broadcasts over the leading draw axis.

    Args:
        scm: An SCM already run once through every layer.
        h0: (T, H) output of the first layer, shared by all draws.
        col_y: y's column in the concatenated per-layer outputs.
        n_draws: Number of draws.

    Returns:
        (T, n_draws) target draws.
    """
    h = h0.unsqueeze(0).expand(n_draws, *h0.shape)
    offset = 0
    for layer in scm.layers[1:]:
        h = layer(h)
        if col_y < offset + h.shape[-1]:
            return h[..., col_y - offset].T
        offset += h.shape[-1]
    raise IndexError(f"target column {col_y} beyond {offset} generated columns")


@torch.no_grad()
def sample_with_oracle(
    scm: nn.Module, n_oracle: int, chunk: int = ORACLE_CHUNK
) -> tuple[Tensor, Tensor, Tensor]:
    """Draw one dataset plus ``n_oracle`` independent re-draws of its target (raw space).

    Draw 0 is exactly ``MLPSCM.forward`` / ``TreeSCM.forward``: a plain (T, ·) pass that fits
    every lazy layer (StdScaleLayer, RandomScaleLayer, trees) and picks the columns with the
    upstream RNG order, so X and y are bit-identical to ``scm()`` under the same seed. The
    oracle draws then re-run layers 1.. on the fixed first-layer output in chunks of ``chunk``
    draws, reusing that state and the same columns; only the noise is new. Runs under
    ``torch.no_grad()``: oracle draws never need gradients.

    Args:
        scm: An un-run MLPSCM or TreeSCM with a single output.
        n_oracle: Number of oracle draws (>= 2).
        chunk: Oracle draws per batched pass (bounds peak memory).

    Returns:
        X: (T, num_features) features of the realized draw.
        y: (T,) realized target. As upstream, a NaN draw becomes X = 0, y = -100.
        y_oracle: (T, n_oracle) oracle draws of y; all NaN when the realized draw was NaN.
            Non-finite draws are NaN, so the reference masks the dataset.

    Raises:
        ValueError: If n_oracle < 2, chunk < 1, or the SCM has more than one output.
    """
    if n_oracle < 2:
        raise ValueError(f"n_oracle must be >= 2, got {n_oracle}")
    if chunk < 1:
        raise ValueError(f"chunk must be >= 1, got {chunk}")
    if scm.num_outputs != 1:
        raise ValueError(f"single-output SCMs only, got num_outputs={scm.num_outputs}")
    wrap_trees_fit_once(scm)
    causes = scm.xsampler.sample()
    outputs = [causes]
    for layer in scm.layers:
        outputs.append(layer(outputs[-1]))
    h0 = outputs[1]
    X, y, col_y = _choose_columns(scm, causes, outputs[2:])
    del outputs

    y_oracle = torch.cat(
        [
            _redraw_target(scm, h0, col_y, min(chunk, n_oracle - k))
            for k in range(0, n_oracle, chunk)
        ],
        dim=-1,
    )
    y_oracle = torch.where(torch.isfinite(y_oracle), y_oracle, float("nan"))
    if torch.isnan(X).any() or torch.isnan(y).any():
        X = torch.zeros_like(X)
        y = torch.full_like(y, -100.0)
        y_oracle = torch.full_like(y_oracle, float("nan"))
    return X, y, y_oracle.contiguous()


def oracle_to_target_space(y_oracle: Tensor, y_raw: Tensor, train_size: int) -> Tensor:
    """Map raw oracle draws into the training target space of the realized y.

    Applies the two affines the generator applies to y, both fitted on the *realized* y:
    Reg2Cls ``standard_scaling`` (all-row nanmean / nanstd with ddof=1, clipped to ±100),
    then ``restandardize_by_train`` (context-row mean / population std).

    Args:
        y_oracle: (T, M) raw oracle draws.
        y_raw: (T,) raw realized target.
        train_size: Number of context rows.

    Returns:
        (T, M) oracle draws in the same space as the batch's y.
    """
    mean = torch.nanmean(y_raw)
    ddof = 1 if y_raw.shape[0] > 1 else 0
    std = torch_nanstd(y_raw.unsqueeze(-1), dim=0, ddof=ddof).squeeze(-1).clip(min=1e-6)

    def scale(v: Tensor) -> Tensor:
        return torch.clip((v - mean) / std, min=-100.0, max=100.0)

    # restandardize_by_train's affine, fitted on the realized y's context rows.
    ytr = scale(y_raw)[:train_size]
    mu, sd = ytr.mean(), ytr.std(unbiased=False)
    z = scale(y_oracle)
    return z - mu if float(sd) < 1e-6 else (z - mu) / sd
