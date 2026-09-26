"""A larger real-data regression training corpus drawn from OpenML.

G2 showed that continued training on the 10-task OpenML-335 dev pool specializes the
released model to those tasks. This module selects a broad pool of OpenML regression
tasks for training, excluding the validation and test datasets by name here and by
content fingerprint later (``experiments/corpus/build_regression_corpus.py --verify``).
"""

import pandas as pd

from tabzz.eval.tabarena.loader import TaskSpec, _OpenMLSource
from tabzz.eval.tabarena.overlap import normalize_name

# OpenML hosts large synthetic generators among its regression tasks; they are not real data.
_SYNTHETIC_PREFIXES = ("bng(", "fri_c", "friedman", "synthetic")


def select_candidates(
    tasks: pd.DataFrame,
    *,
    exclude_names: list[str],
    min_rows: int = 500,
    max_rows: int = 200_000,
    max_features: int = 100,
    min_features: int = 1,
) -> pd.DataFrame:
    """Filter an OpenML regression task listing down to one task per real dataset.

    Args:
        tasks: ``openml.tasks.list_tasks(task_type=SUPERVISED_REGRESSION,
            output_format="dataframe")``.
        exclude_names: Dataset names that must not be trained on (validation and test
            pools); matched after :func:`normalize_name`.
        min_rows: Minimum instances (a batch draws up to ``max_seq_len`` rows).
        max_rows: Maximum instances (keeps downloads and caches manageable).
        max_features: Maximum features, target excluded.
        min_features: Minimum features, target excluded.

    Returns:
        Rows of ``tasks`` sorted by name: active, with a target, within the size bounds,
        not synthetic, not excluded; one task per dataset (10-fold CV preferred, then
        lowest task id) and one dataset per normalized name (lowest dataset id).
    """
    t = tasks.copy()
    n_feat = t["NumberOfFeatures"].astype(float) - 1
    n_rows = t["NumberOfInstances"].astype(float)
    lower = t["name"].str.lower()
    keep = (
        (t["status"] == "active")
        & t["target_feature"].notna()
        & n_rows.between(min_rows, max_rows)
        & n_feat.between(min_features, max_features)
        & ~lower.str.startswith(_SYNTHETIC_PREFIXES)
    )
    t = t[keep].copy()
    t["_norm"] = t["name"].map(normalize_name)
    t = t[~t["_norm"].isin({normalize_name(n) for n in exclude_names})]
    t["_cv"] = ~t["estimation_procedure"].astype(str).str.contains("10-fold")
    t = t.sort_values(["did", "_cv", "tid"]).drop_duplicates("did")
    t = t.sort_values("did").drop_duplicates("_norm")
    return t.drop(columns=["_norm", "_cv"]).sort_values("name", key=lambda s: s.str.lower())


class OpenMLTaskListSource(_OpenMLSource):
    """OpenML source over an explicit task-id list instead of a benchmark suite.

    Args:
        task_ids: OpenML regression task ids.
    """

    def __init__(self, task_ids: list[int]) -> None:
        super().__init__()
        self.task_ids = sorted(int(t) for t in task_ids)

    def list_regression_tasks(self) -> list[TaskSpec]:
        """The given tasks (sizes filled in on load)."""
        return [TaskSpec(task_id=t, name=str(t), n_rows=0, n_features=0) for t in self.task_ids]
