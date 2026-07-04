import pytest

from tabzz.eval.tabarena import build_partition, load_partition, save_partition
from tabzz.eval.tabarena import partition as partition_mod


def test_committed_partition_disjoint_and_nonempty():
    part = load_partition()
    assert set(part["dev"]).isdisjoint(part["held_out"])
    assert len(part["dev"]) > 0 and len(part["held_out"]) > 0


def test_build_partition_deterministic_and_disjoint():
    ids = list(range(100, 130))
    a = build_partition(ids, held_out_frac=0.4, seed=0)
    b = build_partition(ids, held_out_frac=0.4, seed=0)
    assert a == b
    assert set(a["dev"]).isdisjoint(a["held_out"])
    assert sorted(a["dev"] + a["held_out"]) == sorted(ids)
    assert len(a["held_out"]) == int(round(len(ids) * 0.4))


def test_build_partition_different_seed_differs():
    ids = list(range(100, 130))
    assert build_partition(ids, seed=0) != build_partition(ids, seed=1)


def test_save_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(partition_mod, "_PARTITION_PATH", tmp_path / "p.json")
    part = {"dev": [3, 1, 2], "held_out": [5, 4]}
    save_partition(part)
    loaded = load_partition()
    assert loaded == {"dev": [1, 2, 3], "held_out": [4, 5]}


def test_save_rejects_overlap(tmp_path, monkeypatch):
    monkeypatch.setattr(partition_mod, "_PARTITION_PATH", tmp_path / "p.json")
    with pytest.raises(ValueError):
        save_partition({"dev": [1, 2], "held_out": [2, 3]})
