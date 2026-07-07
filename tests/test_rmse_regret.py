import torch

from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.losses.crps import CRPSLoss
from tabzz.losses.rmse import RMSEMetric
from tabzz.priors.baselines import RegretBaseline, make_baseline

NUM_Q = 21


def _batch(B=3, train=24, test=8, H=5):
    T = train + test
    return SyntheticBatch(
        X=torch.randn(B, T, H),
        y=torch.randn(B, T),
        d=torch.full((B,), H, dtype=torch.long),
        seq_lens=torch.full((B,), T, dtype=torch.long),
        train_sizes=torch.full((B,), train, dtype=torch.long),
        task="regression",
    )


# --- RMSEMetric --------------------------------------------------------------


def test_rmse_metric_shape_and_nonneg():
    m = RMSEMetric(num_quantiles=NUM_Q)
    out = m(torch.randn(3, 8, NUM_Q), _batch())
    assert out.shape == (3,)
    assert (out >= 0).all() and torch.isfinite(out).all()


def test_rmse_metric_value_matches_manual():
    B, test, H, train = 2, 4, 3, 6
    batch = SyntheticBatch(
        X=torch.zeros(B, train + test, H),
        y=torch.zeros(B, train + test),  # y_test = 0
        d=torch.full((B,), H, dtype=torch.long),
        seq_lens=torch.full((B,), train + test, dtype=torch.long),
        train_sizes=torch.full((B,), train, dtype=torch.long),
        task="regression",
    )
    pred = torch.full((B, test, NUM_Q), 2.0)  # mean-of-quantiles = 2, y_test = 0
    out = RMSEMetric(NUM_Q)(pred, batch)
    assert torch.allclose(out, torch.full((B,), 2.0), atol=1e-5)


def test_rmse_metric_is_not_proper():
    assert RMSEMetric(NUM_Q).is_strictly_proper is False


# --- RegretBaseline(metric="rmse") ------------------------------------------


def test_regret_rmse_baseline_valid_scores():
    rb = RegretBaseline(CRPSLoss(NUM_Q), num_quantiles=NUM_Q, backend="histgbr", metric="rmse")
    out = rb(_batch())
    assert out.shape == (3,)
    assert torch.isfinite(out).all() and (out >= 0).all()


def test_regret_rmse_not_proper_but_crps_is():
    assert RegretBaseline(CRPSLoss(NUM_Q), metric="rmse").requires_proper_loss is False
    assert RegretBaseline(CRPSLoss(NUM_Q), metric="crps").requires_proper_loss is True


def test_regret_rmse_trivial_floor_on_small_train():
    rb = RegretBaseline(
        CRPSLoss(NUM_Q), num_quantiles=NUM_Q, backend="histgbr", metric="rmse", min_train_rows=100
    )
    out = rb(_batch(train=10))  # 10 < 100 -> mean(y_train) point floor
    assert out.shape == (3,) and torch.isfinite(out).all() and (out >= 0).all()


# --- factory -----------------------------------------------------------------


def test_factory_regret_rmse():
    rb = make_baseline("regret_rmse", CRPSLoss(NUM_Q))
    assert isinstance(rb, RegretBaseline)
    assert rb.metric == "rmse" and rb.requires_proper_loss is False


def test_config_headline_rmse_exists():
    from experiments.paper1.configs import CONFIGS

    cfg = CONFIGS["headline_rmse"]
    assert cfg.reward == "regret_rmse" and cfg.loss == "crps" and cfg.update == "round"
