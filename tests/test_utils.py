import torch
import pytest
from pathlib import Path
from tabzz.utils.seed import set_seed
from tabzz.utils.device import get_device
from tabzz.utils.checkpoint import save_checkpoint, load_checkpoint


def test_set_seed_reproducibility():
    set_seed(42)
    a = torch.randn(3)
    set_seed(42)
    b = torch.randn(3)
    assert torch.allclose(a, b)


def test_get_device_returns_device():
    device = get_device()
    assert isinstance(device, torch.device)


def test_checkpoint_roundtrip(tmp_path):
    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.Adam(model.parameters())
    path = tmp_path / "ckpt.pt"
    save_checkpoint(model, optimizer, epoch=3, loss=0.5, path=str(path))
    new_model = torch.nn.Linear(4, 2)
    new_opt = torch.optim.Adam(new_model.parameters())
    meta = load_checkpoint(str(path), new_model, new_opt)
    assert meta["epoch"] == 3
    assert meta["loss"] == pytest.approx(0.5)
    for p1, p2 in zip(model.parameters(), new_model.parameters()):
        assert torch.allclose(p1, p2)
