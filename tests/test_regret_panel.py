import torch

from tabzz.eval.regret_panel import compute_regret_panel


def test_regret_panel_keys():
    before = torch.tensor([1.0, 1.5, 2.0])
    after = torch.tensor([0.8, 1.0, 1.5])
    ref = torch.tensor([0.5, 0.5, 0.5])
    panel = compute_regret_panel(before, after, ref)
    assert set(panel.keys()) == {
        "regret_before",
        "regret_after",
        "regret_reduction",
        "frac_improved",
        "mean_loss_before",
        "mean_loss_after",
    }


def test_regret_panel_reduction_positive():
    before = torch.tensor([1.0, 2.0])
    after = torch.tensor([0.5, 1.0])
    ref = torch.zeros(2)
    panel = compute_regret_panel(before, after, ref)
    assert panel["regret_reduction"] > 0


def test_regret_panel_frac_improved():
    before = torch.tensor([1.0, 1.0, 1.0])
    after = torch.tensor([0.5, 2.0, 0.5])  # 2 of 3 improved
    ref = torch.zeros(3)
    panel = compute_regret_panel(before, after, ref)
    assert abs(panel["frac_improved"] - 2 / 3) < 1e-5


def test_regret_clamp_at_zero():
    """Negative regret (model beats reference) is clamped to 0."""
    before = torch.tensor([0.1])  # below reference
    after = torch.tensor([0.05])
    ref = torch.tensor([0.5])  # reference is better than model
    panel = compute_regret_panel(before, after, ref)
    assert panel["regret_before"] == 0.0
    assert panel["regret_after"] == 0.0
