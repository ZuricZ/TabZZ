import inspect

import pandas as pd
import pytest

from tabzz.eval.slices import freeze_tilted_slice, load_slice


def _released():
    return pd.DataFrame(
        [
            dict(task_id=1, repeat=0, fold=0, crps=0.5, ref_score=0.4),  # reference wins -> tilted
            dict(task_id=2, repeat=0, fold=0, crps=0.3, ref_score=0.4),
            dict(task_id=1, repeat=0, fold=1, crps=0.1, ref_score=0.9),  # other fold ignored
        ]
    )


def test_slice_from_released_dev_folds_only(tmp_path):
    ids = freeze_tilted_slice(_released(), tmp_path / "s.json", folds=(0,))
    assert ids == [1]
    assert load_slice(tmp_path / "s.json") == {"task_ids": [1], "folds": [0]}


def test_slice_cannot_depend_on_arm_outputs():
    params = list(inspect.signature(freeze_tilted_slice).parameters)
    assert params[0] == "released" and not any("arm" in p or "tilt" in p for p in params)


def test_refuses_overwrite(tmp_path):
    p = tmp_path / "s.json"
    freeze_tilted_slice(_released(), p)
    with pytest.raises(FileExistsError):
        freeze_tilted_slice(_released(), p)
