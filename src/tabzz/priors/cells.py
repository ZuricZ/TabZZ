"""Generator-setting cells for the settings-level (RTFM-style) tilt.

A cell fixes the SCM family (MLP or tree) and a tercile bin of ``noise_std``, one of the two
HPs that carry what difficulty the HPs explain (difficulty probe, 2026-09-29). MLP cells are
further split by a tercile bin of ``init_std``: 3 (noise) × 3 (init) = 9 ``mlp_n{0..2}_i{0..2}``
cells. TreeSCM ignores ``init_std`` entirely (see the tree branch of ``_build_scm`` in
``adapters/scm_factory.py``, no ``init_std`` key is read), so splitting tree cells by it would
only duplicate the same generator 3x; tree cells are therefore just 3 ``tree_n{0..2}`` cells,
filtered on ``noise_std`` alone. The tilt then reweights 9 + 3 = 12 cells instead of datasets.
"""

import numpy as np

from tabzz.adapters.tabicl_prior import TabICLPrior
from tabzz.adapters.upstream_hp import sample_upstream_hp_dicts
from tabzz.config.base import PriorConfig
from tabzz.utils.seed import preserved_global_rng, seed_all

_KEYS = ("noise_std", "init_std")


def hp_bin_edges(n_draws: int = 2000, seed: int = 0) -> dict[str, tuple[float, float]]:
    """Tercile edges of ``noise_std`` and ``init_std`` under the upstream HP prior.

    Args:
        n_draws: Upstream HP draws used to estimate the terciles.
        seed: Seed for the draws (global RNG state is preserved).

    Returns:
        {key: (lower edge, upper edge)}.
    """
    with preserved_global_rng():
        seed_all(seed)
        hps = sample_upstream_hp_dicts(n_draws, 1, device="cpu")
    edges = {}
    for k in _KEYS:
        v = np.array([float(h[k]) for h in hps])
        lo, hi = np.quantile(v, [1 / 3, 2 / 3])
        edges[k] = (float(lo), float(hi))
    return edges


def _bin(x: float, edges: tuple[float, float]) -> int:
    return 0 if x <= edges[0] else (1 if x <= edges[1] else 2)


def make_cell_priors(
    prior_cfg: PriorConfig, device: str, edges: dict[str, tuple[float, float]] | None = None
) -> dict[str, TabICLPrior]:
    """One restricted TabICLPrior per generator-setting cell.

    MLP cells fix (noise bin, init bin): 9 ``mlp_n{0..2}_i{0..2}`` cells. Tree cells fix only
    the noise bin (TreeSCM ignores ``init_std``, splitting on it would duplicate the same
    generator): 3 ``tree_n{0..2}`` cells. 9 + 3 = 12 cells total.

    Args:
        prior_cfg: Shared prior configuration.
        device: Torch device string.
        edges: Bin edges; computed with :func:`hp_bin_edges` when None.

    Returns:
        {cell name: prior}, 12 entries named ``"mlp_n{0..2}_i{0..2}"`` (9) or
        ``"tree_n{0..2}"`` (3).
    """
    edges = edges or hp_bin_edges()
    cells = {}
    for ni in range(3):
        for ii in range(3):

            def keep_mlp(hp: dict, ni: int = ni, ii: int = ii) -> bool:
                return (
                    _bin(float(hp["noise_std"]), edges["noise_std"]) == ni
                    and _bin(float(hp["init_std"]), edges["init_std"]) == ii
                )

            cells[f"mlp_n{ni}_i{ii}"] = TabICLPrior(
                prior_cfg, device=device, hp_filter=keep_mlp, mix_probas=(1.0, 0.0)
            )
    for ni in range(3):

        def keep_tree(hp: dict, ni: int = ni) -> bool:
            return _bin(float(hp["noise_std"]), edges["noise_std"]) == ni

        cells[f"tree_n{ni}"] = TabICLPrior(
            prior_cfg, device=device, hp_filter=keep_tree, mix_probas=(0.0, 1.0)
        )
    return cells
