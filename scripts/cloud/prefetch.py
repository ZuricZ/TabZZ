"""Download everything a G2 run touches, so training and eval never block on the network.

Released TabICL-v2 regressor weights; the OpenML regression suite 335 (train/val pools and
the overlap guard); every BeyondArena regression table (the "all" test pool); and the kept
datasets of the training corpus (``experiments/corpus/train_corpus.csv``). Everything lands
in the standard HF / OpenML caches (under $HOME, which persists on the rented box).
"""

import time
from pathlib import Path

import torch

CORPUS_CSV = Path(__file__).resolve().parents[2] / "experiments/corpus/train_corpus.csv"


def main() -> None:
    """Fetch weights and datasets, printing what was cached."""
    t0 = time.perf_counter()
    from tabzz.adapters.tabicl_model import _load_pretrained_module

    _load_pretrained_module(torch.device("cpu"))
    print(f"weights: TabICL-v2 regressor cached ({time.perf_counter() - t0:.0f}s)")

    from tabzz.eval.tabarena import BeyondArenaSource, default_source

    sources = [("openml suite 335", default_source()), ("beyondarena", BeyondArenaSource())]
    for name, source in sources:
        specs = source.list_regression_tasks()
        for s in specs:
            source.load_task(s.task_id)
        print(f"{name}: {len(specs)} tasks cached ({time.perf_counter() - t0:.0f}s)")

    if CORPUS_CSV.exists():
        import pandas as pd

        from tabzz.eval.tabarena.corpus import OpenMLTaskListSource

        corpus = pd.read_csv(CORPUS_CSV)
        src = OpenMLTaskListSource(corpus.loc[corpus["keep"], "tid"].astype(int).tolist())
        for tid in src.task_ids:
            src.load_task(tid)
        n = len(src.task_ids)
        print(f"training corpus: {n} tasks cached ({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
