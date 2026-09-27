"""Oracle draws for a synthetic dataset: the generator's own noise, re-drawn.

The cause-conditional oracle (design 2026-09-27, §3) is the law of y given the dataset's
root causes and generator. It is estimated by re-running every GaussianNoise layer with
the causes, weights, trees and column choice held fixed. Draw 0 is the realized dataset;
draws 1..M are the oracle ensemble, so they are independent of the realized y.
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
    would change the function, not only the noise. Accepts (T, d) or (D, T, d) inputs; a
    batched first call fits on draw 0, which is what the upstream forward would have seen.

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


@torch.no_grad()
def sample_with_oracle(scm: nn.Module, n_oracle: int) -> tuple[Tensor, Tensor, Tensor]:
    """Draw one dataset plus ``n_oracle`` independent re-draws of its target (raw space).

    Mirrors ``MLPSCM.forward`` / ``TreeSCM.forward`` (same layer walk and ``handle_outputs``
    column choice, computed once), with the noise layers run on 1 + n_oracle stacked draws.
    Runs without autograd: oracle draws never need gradients, so the whole function executes
    under ``torch.no_grad()``.

    Args:
        scm: An un-run MLPSCM or TreeSCM with a single output.
        n_oracle: Number of oracle draws (>= 2).

    Returns:
        X: (T, num_features) features of the realized draw.
        y: (T,) realized target. As upstream, a NaN draw becomes X = 0, y = -100.
        y_oracle: (T, n_oracle) oracle draws of y; all NaN when the realized draw was NaN.
            Other non-finite values are kept for the caller to mask.

    Raises:
        ValueError: If n_oracle < 2 or the SCM has more than one output.
    """
    if n_oracle < 2:
        raise ValueError(f"n_oracle must be >= 2, got {n_oracle}")
    if scm.num_outputs != 1:
        raise ValueError(f"single-output SCMs only, got num_outputs={scm.num_outputs}")
    wrap_trees_fit_once(scm)
    causes = scm.xsampler.sample()
    h = scm.layers[0](causes)
    h = h.unsqueeze(0).expand(n_oracle + 1, *h.shape).contiguous()
    outs = []
    for layer in scm.layers[1:]:
        h = layer(h)
        outs.append(h)

    if scm.is_causal:
        flat = torch.cat(outs, dim=-1)
        width = flat.shape[-1]
        if scm.in_clique:
            start = random.randint(0, width - scm.num_outputs - scm.num_features)
            perm = start + torch.randperm(scm.num_outputs + scm.num_features, device=flat.device)
        else:
            perm = torch.randperm(width - 1, device=flat.device)
        idx_x = perm[scm.num_outputs : scm.num_outputs + scm.num_features]
        idx_y = list(range(-scm.num_outputs, 0)) if scm.y_is_effect else perm[: scm.num_outputs]
        if scm.sort_features:
            idx_x, _ = torch.sort(idx_x)
        X = flat[0][:, idx_x]
        y_all = flat[:, :, idx_y][..., 0]
    else:
        X = causes
        y_all = outs[-1][..., 0]

    y, y_oracle = y_all[0], y_all[1:].T.contiguous()
    if torch.isnan(X).any() or torch.isnan(y).any():
        X = torch.zeros_like(X)
        y = torch.full_like(y, -100.0)
        y_oracle = torch.full_like(y_oracle, float("nan"))
    return X, y, y_oracle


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
