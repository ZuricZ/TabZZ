import numpy as np

from tabzz.eval.tabarena import BeyondArenaSource
from tabzz.eval.tabarena.beyondarena import load_metadata
from tabzz.eval.tabarena.runner import _assert_no_leakage


def test_vendored_metadata_has_regression_datasets():
    rows = load_metadata()
    assert len(rows) >= 40  # 44 regression datasets vendored
    assert {"dataset_name", "target_name", "task_type", "num_instances"} <= set(rows[0])
    assert {r["task_type"] for r in rows} <= {"random", "temporal", "grouped"}


def test_source_filters_to_small_iid_regression():
    src = BeyondArenaSource(max_instances=10000, task_types=("random",))
    specs = src.list_regression_tasks()
    assert len(specs) == 17  # small IID regression subset
    names = {s.name for s in specs}
    assert "airfoil_self_noise" in names and "forest_fires" in names
    for s in specs:
        assert s.n_rows <= 10000


def test_task_types_selects_regime():
    allt = ("random", "grouped", "temporal")
    all_reg = BeyondArenaSource(max_instances=None, task_types=allt).list_regression_tasks()
    iid = BeyondArenaSource(max_instances=None, task_types=("random",)).list_regression_tasks()
    non = BeyondArenaSource(
        max_instances=None, task_types=("grouped", "temporal")
    ).list_regression_tasks()
    assert len(all_reg) == 44 and len(iid) == 26 and len(non) == 18  # 11 temporal + 7 grouped


def test_iid_splits_are_leak_safe():
    src = BeyondArenaSource(max_instances=10000)
    tid = src.list_regression_tasks()[0].task_id
    src._nrows[tid] = 300  # pretend the data has 300 rows (skip HF download)
    splits = src.load_splits(tid)
    assert len(splits) == src.n_folds * src.n_folds
    for sp in splits:
        _assert_no_leakage(sp)
        assert sp.split_type == "iid" and len(sp.test_idx) > 0 and len(sp.train_idx) > 0


def test_grouped_splits_are_group_disjoint():
    src = BeyondArenaSource(max_instances=None, task_types=("grouped",))
    tid = src.list_regression_tasks()[0].task_id
    groups = np.repeat(np.arange(6), 5)  # 6 groups × 5 rows = 30 rows
    src._splitkey[tid] = groups
    splits = src._grouped_splits(tid)
    assert len(splits) == src.n_folds
    for sp in splits:
        _assert_no_leakage(sp)
        assert sp.split_type == "grouped"
        # no group shared across train/val/test, the leak-safety property
        assert set(groups[sp.train_idx]).isdisjoint(groups[sp.test_idx])
        assert set(groups[sp.val_idx]).isdisjoint(groups[sp.test_idx])


def test_temporal_splits_are_time_ordered():
    src = BeyondArenaSource(max_instances=None, task_types=("temporal",))
    tid = src.list_regression_tasks()[0].task_id
    times = np.random.default_rng(0).normal(size=60)  # unordered timestamps
    src._splitkey[tid] = times
    splits = src._temporal_splits(tid)
    assert len(splits) == src.n_folds
    for sp in splits:
        _assert_no_leakage(sp)
        assert sp.split_type == "temporal"
        # no lookahead: every train (and val) time precedes every test time
        assert times[sp.train_idx].max() <= times[sp.test_idx].min()
        if len(sp.val_idx):
            assert times[sp.val_idx].max() <= times[sp.test_idx].min()


def test_table_loads_without_pyarrow_via_hub_parquet(tmp_path, monkeypatch):
    """Default path: read the dataset's parquet files via the hub + fastparquet."""
    import pandas as pd

    from tabzz.eval.tabarena import beyondarena

    for v, rows in (("1", [1.0, 2.0]), ("2", [3.0])):
        d = tmp_path / "toy" / v
        d.mkdir(parents=True)
        pd.DataFrame({"x": rows, "y": rows}).to_parquet(d / "dataset.parquet", engine="fastparquet")

    calls = {}

    def fake_snapshot(repo_id, repo_type, allow_patterns):
        calls["args"] = (repo_id, repo_type, allow_patterns)
        return str(tmp_path)

    monkeypatch.setattr(beyondarena, "_USE_HF_DATASETS", False)
    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot)
    df = beyondarena._load_table("toy")
    assert calls["args"] == ("TabArena/BeyondArena", "dataset", ["toy/*/dataset.parquet"])
    assert df["y"].tolist() == [1.0, 2.0, 3.0]


def test_hub_parquet_categoricals_match_hf_datasets_dtypes(tmp_path, monkeypatch):
    """fastparquet returns dictionary columns as `category`; HF datasets returns plain values.

    Numeric categoricals must come back numeric (so they are standardized, not ordinal-encoded)
    and string categoricals as object, matching the pyarrow/`datasets` path.
    """
    import pandas as pd

    from tabzz.eval.tabarena import beyondarena

    d = tmp_path / "toy" / "1"
    d.mkdir(parents=True)
    df = pd.DataFrame(
        {
            "angle": pd.Categorical([0.0, 12.3, 4.0]),
            "drug": pd.Categorical(["a", "b", "a"]),
            "y": [1.0, 2.0, 3.0],
        }
    )
    df.to_parquet(d / "dataset.parquet", engine="fastparquet")
    monkeypatch.setattr(beyondarena, "_USE_HF_DATASETS", False)
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda **_: str(tmp_path))
    out = beyondarena._load_table("toy")
    assert str(out["angle"].dtype) == "float64" and out["angle"].tolist() == [0.0, 12.3, 4.0]
    assert str(out["drug"].dtype) == "object" and out["drug"].tolist() == ["a", "b", "a"]
