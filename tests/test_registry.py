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


def test_make_loss_decoupled():
    from tabzz.losses.decoupled import DecoupledLoss

    loss = make_loss("decoupled", num_quantiles=99, lambda_nu=0.1)
    assert isinstance(loss, DecoupledLoss)
    assert loss.num_quantiles == 99
    assert loss.lambda_nu == 0.1


def test_make_loss_signal_crps():
    from tabzz.losses.signal_crps import SignalCRPS

    loss = make_loss("signal_crps", num_quantiles=99)
    assert isinstance(loss, SignalCRPS)
    assert loss.num_quantiles == 99
    assert loss.is_strictly_proper is True
