"""TabArena regression evaluation harness.

Public surface for evaluating a TabZZ regression checkpoint on the TabArena
benchmark, in either in-context or real-data-finetuning mode, over a fixed
dev/held-out task partition. Three modules: :mod:`.loader` (data access,
task partition — the only ``tabarena`` importer), :mod:`.pipeline` (per-split
prep + prediction strategies), and :mod:`.runner` (orchestration + reporting).
The ``tabarena`` package is an optional ``[bench]`` dependency; the harness (and
its tests) runs without it.
"""

from tabzz.eval.tabarena.beyondarena import BeyondArenaSource
from tabzz.eval.tabarena.loader import (
    Split,
    TabArenaSource,
    TaskData,
    TaskSpec,
    build_partition,
    default_source,
    load_partition,
    save_partition,
)
from tabzz.eval.tabarena.pipeline import (
    FinetuneConfig,
    FinetunePredictor,
    InContextPredictor,
    LoadedCheckpointPredictor,
    Predictor,
    batch_from_split,
    finetune_on_task,
    preprocess_split,
)
from tabzz.eval.tabarena.runner import (
    RunResult,
    SplitRecord,
    evaluate_task,
    format_summary,
    run_tabarena,
    summarize,
    to_csv,
)

__all__ = [
    "BeyondArenaSource",
    "Split",
    "TabArenaSource",
    "TaskData",
    "TaskSpec",
    "build_partition",
    "default_source",
    "load_partition",
    "save_partition",
    "FinetuneConfig",
    "FinetunePredictor",
    "InContextPredictor",
    "LoadedCheckpointPredictor",
    "Predictor",
    "batch_from_split",
    "finetune_on_task",
    "preprocess_split",
    "RunResult",
    "SplitRecord",
    "evaluate_task",
    "format_summary",
    "run_tabarena",
    "summarize",
    "to_csv",
]
