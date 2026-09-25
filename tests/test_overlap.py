import numpy as np
import pytest

from tabzz.eval.tabarena.loader import TaskData
from tabzz.eval.tabarena.overlap import assert_disjoint, fingerprint


def _td(i, y):
    return TaskData(task_id=i, X=np.zeros((len(y), 2)), y=np.asarray(y, float), categorical_mask=np.zeros(2, bool))


def test_same_target_same_fingerprint_despite_row_order():
    y = np.arange(100.0)
    assert fingerprint(_td(1, y)) == fingerprint(_td(2, y[::-1]))


def test_overlap_by_content_raises():
    y = np.random.default_rng(0).normal(size=200)
    with pytest.raises(ValueError, match="overlap"):
        assert_disjoint([("421", _td(1, y))], [("concrete", _td(9, y))])


def test_overlap_by_name_raises():
    with pytest.raises(ValueError, match="overlap"):
        assert_disjoint([("Concrete_Compressive", _td(1, np.arange(5.0)))], [("concrete-compressive", _td(2, np.arange(7.0)))])


def test_disjoint_passes():
    assert_disjoint([("a", _td(1, np.arange(5.0)))], [("b", _td(2, np.arange(9.0)))])
