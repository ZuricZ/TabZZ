import numpy as np
import pytest

from tabzz.eval.tabarena import build_partition, load_partition, save_partition
from tabzz.eval.tabarena import loader as loader_mod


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
    monkeypatch.setattr(loader_mod, "_PARTITION_PATH", tmp_path / "p.json")
    part = {"dev": [3, 1, 2], "held_out": [5, 4]}
    save_partition(part)
    loaded = load_partition()
    assert loaded == {"dev": [1, 2, 3], "held_out": [4, 5]}


def test_save_rejects_overlap(tmp_path, monkeypatch):
    monkeypatch.setattr(loader_mod, "_PARTITION_PATH", tmp_path / "p.json")
    with pytest.raises(ValueError):
        save_partition({"dev": [1, 2], "held_out": [2, 3]})


def test_sanitize_features_handles_text_columns_openml_marks_numeric():
    """OpenML "string" columns arrive as object dtype with categorical=False; training
    preprocessing would crash on them."""
    import pandas as pd

    from tabzz.eval.tabarena.loader import sanitize_features

    n = 400
    df = pd.DataFrame(
        {
            "num": np.arange(n, dtype=float),
            "num_as_text": [str(i / 2) for i in range(n)],
            "ethnicity": ["Hispanic", "White", "Black", "Asian"] * (n // 4),
            "review": [f"free text number {i}" for i in range(n)],
            "nominal": pd.Categorical(["a", "b"] * (n // 2)),
        }
    )
    X, cat, names = sanitize_features(df, [False, False, False, False, True])
    assert names == ["num", "num_as_text", "ethnicity", "nominal"]
    assert cat.tolist() == [False, False, True, True]
    assert X[:, 1].astype(float)[3] == 1.5
    assert X[:, 2].dtype == object


def test_sanitize_features_leaves_clean_frames_unchanged():
    import pandas as pd

    from tabzz.eval.tabarena.loader import sanitize_features

    df = pd.DataFrame({"a": [1.0, 2.0, np.nan], "c": pd.Categorical(["x", "y", "x"])})
    X, cat, names = sanitize_features(df, [False, True])
    assert pd.DataFrame(X).equals(pd.DataFrame(df.to_numpy()))  # NaN-aware
    assert cat.tolist() == [False, True] and names == ["a", "c"]
