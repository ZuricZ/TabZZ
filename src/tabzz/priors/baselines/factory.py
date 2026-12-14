"""Factory for constructing baselines by name (the D1×D2 propriety seam)."""

from tabzz.interfaces.scoring import ScoringRule

from .base import Baseline, OracleBaseline, ProgressBaseline
from .regret import RegretBaseline
from .sklearn_baseline import SurrogateBaseline


def make_baseline(name: str, loss_fn=None) -> Baseline:
    """Construct a Baseline by name.

    The D1×D2 seam: regret and oracle baselines require a proper scoring rule
    as the training loss (their ``requires_proper_loss`` is True). Pass the
    same ``loss_fn`` used for training so the reference and the model are
    scored on the same scale.

    Args:
        name: One of "progress", "surrogate", "regret", "oracle", "oracle_mc",
            "regret_best".
        loss_fn: The training loss (required for "regret", "oracle", "oracle_mc",
            and "regret_best"). Must be a ScoringRule with is_strictly_proper=True.

    Returns:
        The constructed Baseline.

    Raises:
        ValueError: If name is unknown or loss_fn is missing/improper for
            regret/oracle/oracle_mc/regret_best baselines.
    """
    if name == "progress":
        return ProgressBaseline()
    if name == "surrogate":
        return SurrogateBaseline()
    if name in ("regret", "oracle", "regret_rmse", "regret_tabpfn", "oracle_mc", "regret_best"):
        if loss_fn is None:
            raise ValueError(
                f"Baseline '{name}' requires loss_fn (a ScoringRule). "
                "Pass the same loss used for training."
            )
        if not (isinstance(loss_fn, ScoringRule) and loss_fn.is_strictly_proper):
            raise ValueError(
                f"Baseline '{name}' requires a strictly proper scoring rule. "
                f"Got {type(loss_fn).__name__} which is not. "
                "Use loss='crps' or switch to baseline='progress'."
            )
        if name == "oracle":
            return OracleBaseline(loss_fn)
        if name == "oracle_mc":
            from .oracle_mc import OracleMCBaseline

            return OracleMCBaseline(loss_fn)
        if name == "regret_tabpfn":
            # Foundation-model competitor (TabPFN); proper CRPS, GPU forward pass.
            # n_estimators=1 to match TabICL's non-ensembled forward_train (I5).
            from .tabpfn import TabPFNRegretBaseline

            return TabPFNRegretBaseline(loss_fn, n_estimators=1)
        if name == "regret_best":
            from .best_of import BestOfBaseline

            return BestOfBaseline(
                [
                    RegretBaseline(loss_fn, backend="catboost"),
                    RegretBaseline(loss_fn, backend="histgbr"),
                ]
            )
        # regret_rmse: heuristic RMSE reference (cheap MSE GBDT); the training
        # loss stays proper (CRPS), only the reward metric collapses to RMSE.
        return RegretBaseline(loss_fn, metric="rmse" if name == "regret_rmse" else "crps")
    raise ValueError(
        f"Unknown baseline '{name}'. Choose from: 'progress', 'surrogate', "
        "'regret', 'regret_rmse', 'regret_tabpfn', 'regret_best', 'oracle', 'oracle_mc'."
    )
