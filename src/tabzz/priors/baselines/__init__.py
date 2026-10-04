"""Attainable-loss baselines ℓ★(D) for the regret tilt.

Public API is re-exported here so callers keep importing
``from tabzz.priors.baselines import ...`` unchanged after the package split:

    base              Baseline (ABC), OracleBaseline, ProgressBaseline
    oracle_mc         OracleMCBaseline (oracle reference, ensemble CRPS)
    sklearn_baseline  SklearnBaseline, SurrogateBaseline, ScoringFn, nll_scorer
    regret            RegretBaseline (CatBoost / HistGBR GBDT reference)
    tabpfn            TabPFNRegretBaseline (TabPFN FM reference, proper CRPS)
    factory           make_baseline
"""

from .base import Baseline, OracleBaseline, ProgressBaseline
from .best_of import BestOfBaseline
from .factory import make_baseline
from .oracle_mc import OracleMCBaseline
from .regret import RegretBaseline
from .sklearn_baseline import (
    ScoringFn,
    SklearnBaseline,
    SurrogateBaseline,
    nll_scorer,
)
from .tabpfn import TabPFNRegretBaseline

__all__ = [
    "Baseline",
    "BestOfBaseline",
    "OracleBaseline",
    "OracleMCBaseline",
    "ProgressBaseline",
    "SklearnBaseline",
    "SurrogateBaseline",
    "ScoringFn",
    "nll_scorer",
    "RegretBaseline",
    "TabPFNRegretBaseline",
    "make_baseline",
]
