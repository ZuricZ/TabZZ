import torch

from tabzz.losses.registry import make_loss
from tabzz.training.scheme.anchors import DistillAnchor, L2SPAnchor
from tests.helpers import RegressionMockPrior, tiny_regression_model


def _drift(model, ref):
    return sum(((p - r) ** 2).sum() for p, r in zip(model.trainable_parameters(), ref, strict=True))


def _train(anchor_gamma: float, kind: str, opt: str = "sgd") -> float:
    torch.manual_seed(0)
    model = tiny_regression_model()
    ref = [p.detach().clone() for p in model.trainable_parameters()]
    anchor = (L2SPAnchor if kind == "l2sp" else DistillAnchor)(model, anchor_gamma)
    if opt == "adam":
        optimizer = torch.optim.Adam(model.trainable_parameters(), lr=1e-3)
    else:  # sgd
        optimizer = torch.optim.SGD(model.trainable_parameters(), lr=0.05)
    loss_fn = make_loss("crps", num_quantiles=999)
    g = torch.Generator().manual_seed(0)
    prior = RegressionMockPrior(batch_size=2)
    for _ in range(5):
        b = prior.sample(2, generator=g)
        optimizer.zero_grad()
        (loss_fn(model.forward_train(b), b).mean() + anchor.penalty(model, b)).backward()
        optimizer.step()
    return float(_drift(model, ref).detach())


def test_l2sp_reduces_drift():
    assert _train(10.0, "l2sp") < _train(0.0, "l2sp")


def test_distill_reduces_drift():
    assert _train(10.0, "distill", opt="adam") < _train(0.0, "distill", opt="adam")


def test_distill_penalty_increases_with_deviation():
    """Penalty is ~0 at the reference and grows once parameters move."""
    model = tiny_regression_model()
    anchor = DistillAnchor(model, 1.0)
    b = RegressionMockPrior().sample(2, generator=torch.Generator().manual_seed(0))

    # Initial penalty should be near-zero (model matches reference)
    p0 = float(anchor.penalty(model, b).detach())
    assert p0 < 1e-10

    # Update model parameters and check penalty increases
    with torch.no_grad():
        for p in model.trainable_parameters():
            p.add_(0.1)

    p1 = float(anchor.penalty(model, b).detach())
    assert p1 > p0, f"Penalty should increase with deviation: {p0} vs {p1}"


def test_penalty_zero_at_reference():
    model = tiny_regression_model()
    b = RegressionMockPrior().sample(2, generator=torch.Generator().manual_seed(0))
    assert float(L2SPAnchor(model, 1.0).penalty(model, b).detach()) == 0.0
    assert float(DistillAnchor(model, 1.0).penalty(model, b).detach()) < 1e-10


def test_refresh_resnapshots():
    model = tiny_regression_model()
    a = L2SPAnchor(model, 1.0)
    with torch.no_grad():
        for p in model.trainable_parameters():
            p.add_(0.1)
    b = RegressionMockPrior().sample(2, generator=torch.Generator().manual_seed(0))
    assert float(a.penalty(model, b).detach()) > 0
    a.refresh(model)
    assert float(a.penalty(model, b).detach()) == 0.0
