# tests/test_registry.py
import pytest

from tabzz.losses.crps import CRPSLoss
from tabzz.losses.nll import NLLLoss
from tabzz.losses.registry import make_loss


def test_make_nll():
    assert isinstance(make_loss("nll"), NLLLoss)


def test_make_crps_with_kwargs():
    loss = make_loss("crps", num_quantiles=99)
    assert isinstance(loss, CRPSLoss)
    assert loss.tau.shape == (99,)


def test_unknown_name_raises():
    with pytest.raises(ValueError):
        make_loss("does-not-exist")
