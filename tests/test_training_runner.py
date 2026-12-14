"""Training runner: validation, best-checkpoint selection, early stopping, resume."""

from pathlib import Path

import pytest
import torch

from tabzz.training.runner import EarlyStopper, Validator, run_loop
from tests.test_resume import _build


def test_early_stopper_tracks_best_and_patience():
    s = EarlyStopper(patience=2)
    assert s.update(1.0, 0)
    assert not s.update(1.1, 10)
    assert s.update(0.9, 20) and s.best_step == 20
    assert not s.update(0.95, 30) and not s.should_stop
    assert not s.update(0.95, 40) and s.should_stop
    t = EarlyStopper(patience=2)
    t.load_state_dict(s.state_dict())
    assert (t.best, t.best_step, t.should_stop) == (0.9, 20, True)


def test_patience_zero_never_stops():
    s = EarlyStopper(patience=0)
    for i, v in enumerate([1.0, 2.0, 3.0, 4.0]):
        s.update(v, i)
    assert not s.should_stop and s.best_step == 0


def test_validator_is_side_effect_free():
    scheme = _build()
    g = torch.Generator().manual_seed(1)
    batches = [scheme.adversary.prior.sample(4, generator=g) for _ in range(2)]
    v = Validator(scheme.loss_fn, batches)
    scheme.model.train()
    a, b = v(scheme.model), v(scheme.model)
    assert a == b and a > 0
    assert scheme.model.module.training
    assert all(p.grad is None for p in scheme.model.module.parameters())


class _Scripted:
    """Validator stub returning scripted losses in call order."""

    def __init__(self, values: list[float]) -> None:
        self.values = list(values)
        self.calls: list[int] = []

    def __call__(self, model) -> float:
        return self.values.pop(0)


def _snapshot(scheme) -> list[torch.Tensor]:
    return [p.detach().clone() for p in scheme.model.module.parameters()]


def test_run_loop_restores_best_and_stops_early():
    scheme = _build()
    g = torch.Generator().manual_seed(0)
    snaps = {}
    val = _Scripted([1.0, 0.8, 0.5, 0.7, 0.9, 1.2])  # steps 0, 2, 4, 6, 8, 10

    def on_val(step, value):
        snaps[step] = _snapshot(scheme)

    out = run_loop(
        scheme,
        g,
        12,
        validator=val,
        val_every=2,
        stopper=EarlyStopper(patience=2),
        on_val=on_val,
    )
    assert out.stopped_early and out.last_step == 8
    assert out.best_step == 4
    for a, b in zip(snaps[4], _snapshot(scheme), strict=True):
        assert torch.equal(a, b)


def test_run_loop_keeps_released_weights_when_training_only_hurts():
    scheme = _build()
    before = _snapshot(scheme)
    out = run_loop(
        scheme,
        torch.Generator().manual_seed(0),
        4,
        validator=_Scripted([0.5, 0.6, 0.7]),
        val_every=2,
        stopper=EarlyStopper(patience=0),
    )
    assert out.best_step == 0 and not out.stopped_early
    for a, b in zip(before, _snapshot(scheme), strict=True):
        assert torch.equal(a, b)


def test_resume_carries_validation_state(tmp_path: Path):
    vals = [1.0, 0.8, 0.9, 0.95, 0.7, 0.6]  # steps 0,2,4,6,8,10 (one stream)
    straight = _build()
    out_a = run_loop(
        straight,
        torch.Generator().manual_seed(0),
        10,
        validator=_Scripted(vals),
        val_every=2,
        stopper=EarlyStopper(patience=3),
    )

    state = tmp_path / "s.pt"

    class _Stop:
        set = False

    stop = _Stop()
    first = _build()
    v1 = _Scripted(vals)
    calls = {"n": 0}

    def on_val(step, value):
        calls["n"] += 1
        if step == 4:
            stop.set = True

    out_1 = run_loop(
        first,
        torch.Generator().manual_seed(0),
        10,
        validator=v1,
        val_every=2,
        stopper=EarlyStopper(patience=3),
        state_path=str(state),
        stop=stop,
        on_val=on_val,
    )
    assert not out_1.finished and state.exists()

    resumed = _build()
    out_b = run_loop(
        resumed,
        torch.Generator().manual_seed(999),
        10,
        validator=_Scripted(v1.values),
        val_every=2,
        stopper=EarlyStopper(patience=3),
        state_path=str(state),
    )
    assert out_b.finished and out_b.best_step == out_a.best_step == 10
    for a, b in zip(_snapshot(straight), _snapshot(resumed), strict=True):
        assert torch.equal(a, b)


def test_run_loop_without_validation_matches_plain_steps():
    a, b = _build(), _build()
    ga, gb = torch.Generator().manual_seed(0), torch.Generator().manual_seed(0)
    for _ in range(4):
        a.step(ga)
    out = run_loop(b, gb, 4)
    assert out.finished and out.best_step is None
    for x, y in zip(_snapshot(a), _snapshot(b), strict=True):
        assert torch.equal(x, y)


@pytest.mark.parametrize("val_every", [0, 3])
def test_run_loop_logs_running_mean(capsys, val_every):
    run_loop(
        _build(),
        torch.Generator().manual_seed(0),
        4,
        log_every=2,
        validator=_Scripted([1.0, 0.9, 0.8]) if val_every else None,
        val_every=val_every,
    )
    out = capsys.readouterr().out
    assert "train_loss(mean of 2)" in out
