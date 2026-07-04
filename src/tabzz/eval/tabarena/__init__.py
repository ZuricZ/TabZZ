"""TabArena regression evaluation harness.

Public surface for evaluating a TabZZ regression checkpoint on the TabArena
benchmark, in either in-context or real-data-finetuning mode, over a fixed
dev/held-out task partition. The ``tabarena`` package is an optional ``[bench]``
dependency, imported only inside :mod:`.loader`; the rest of the harness (and its
tests) runs without it.
"""

from tabzz.eval.tabarena.bridge import batch_from_split
from tabzz.eval.tabarena.finetune import FinetuneConfig, finetune_on_task
from tabzz.eval.tabarena.loader import (
    Split,
    TabArenaSource,
    TaskData,
    TaskSpec,
    default_source,
)
from tabzz.eval.tabarena.partition import build_partition, load_partition, save_partition
from tabzz.eval.tabarena.predictors import FinetunePredictor, InContextPredictor, Predictor
from tabzz.eval.tabarena.preprocess import preprocess_split
from tabzz.eval.tabarena.report import format_summary, summarize, to_csv
from tabzz.eval.tabarena.runner import RunResult, SplitRecord, evaluate_task, run_tabarena

__all__ = [
    "batch_from_split",
    "FinetuneConfig",
    "finetune_on_task",
    "Split",
    "TabArenaSource",
    "TaskData",
    "TaskSpec",
    "default_source",
    "build_partition",
    "load_partition",
    "save_partition",
    "FinetunePredictor",
    "InContextPredictor",
    "Predictor",
    "preprocess_split",
    "format_summary",
    "summarize",
    "to_csv",
    "RunResult",
    "SplitRecord",
    "evaluate_task",
    "run_tabarena",
]
