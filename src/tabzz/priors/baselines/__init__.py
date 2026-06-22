"""Attainable-loss baselines ℓ★(D) for the regret tilt.

Public API is re-exported here so callers keep importing
``from tabzz.priors.baselines import ...`` unchanged after the package split:

    base              Baseline (ABC), OracleBaseline, ProgressBaseline, SignalRegretBaseline
    sklearn_baseline  SklearnBaseline, SurrogateBaseline, ScoringFn, nll_scorer
    regret            RegretBaseline (CatBoost / HistGBR GBDT reference)
    factory           make_baseline
"""

from .base import Baseline, OracleBaseline, ProgressBaseline, SignalRegretBaseline
from .factory import make_baseline
from .regret import RegretBaseline
from .sklearn_baseline import (
    ScoringFn,
    SklearnBaseline,
    SurrogateBaseline,
    nll_scorer,
)

__all__ = [
    "Baseline",
    "OracleBaseline",
    "ProgressBaseline",
    "SignalRegretBaseline",
    "SklearnBaseline",
    "SurrogateBaseline",
    "ScoringFn",
    "nll_scorer",
    "RegretBaseline",
    "make_baseline",
]
