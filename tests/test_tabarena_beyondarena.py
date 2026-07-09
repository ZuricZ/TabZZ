from tabzz.eval.tabarena import BeyondArenaSource
from tabzz.eval.tabarena.beyondarena import load_metadata
from tabzz.eval.tabarena.runner import _assert_no_leakage


def test_vendored_metadata_has_regression_datasets():
    rows = load_metadata()
    assert len(rows) >= 40  # 44 regression datasets vendored
    assert {"dataset_name", "target_name", "task_type", "num_instances"} <= set(rows[0])
    assert {r["task_type"] for r in rows} <= {"random", "temporal", "grouped"}


def test_source_filters_to_small_iid_regression():
    src = BeyondArenaSource(max_instances=10000, iid_only=True)
    specs = src.list_regression_tasks()
    assert len(specs) == 17  # small IID regression subset
    names = {s.name for s in specs}
    assert "airfoil_self_noise" in names and "forest_fires" in names
    for s in specs:
        assert s.n_rows <= 10000


def test_source_iid_only_excludes_temporal_grouped():
    all_reg = BeyondArenaSource(max_instances=None, iid_only=False).list_regression_tasks()
    iid = BeyondArenaSource(max_instances=None, iid_only=True).list_regression_tasks()
    assert len(all_reg) == 44 and len(iid) == 26  # 11 temporal + 7 grouped excluded


def test_splits_are_leak_safe():
    src = BeyondArenaSource(max_instances=10000)
    tid = src.list_regression_tasks()[0].task_id
    src._nrows[tid] = 300  # pretend the data has 300 rows (skip HF download)
    splits = src.load_splits(tid)
    assert len(splits) == src.n_repeats * src.n_folds
    for sp in splits:
        _assert_no_leakage(sp)  # asserts train/val/test disjoint
        assert sp.split_type == "iid"
        assert len(sp.test_idx) > 0 and len(sp.train_idx) > 0
