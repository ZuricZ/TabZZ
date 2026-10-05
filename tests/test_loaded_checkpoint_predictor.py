import numpy as np
import pytest
import torch

from tabzz.config.base import ModelConfig
from tabzz.eval.tabarena.loader import Split
from tabzz.eval.tabarena.pipeline import LoadedCheckpointPredictor, batch_from_split


@pytest.mark.slow
def test_loaded_checkpoint_predictor_predicts(tmp_path):
    cfg = ModelConfig.tiny()
    cfg.task = "regression"

    # Build a tiny model, save its module state, then load it back through the predictor.
    from tabzz.adapters.tabicl_model import TabICLModel

    model = TabICLModel(cfg, device="cpu")
    ckpt = tmp_path / "m.pt"
    torch.save(
        {
            "model_state_dict": model.module.state_dict(),
            "optimizer_state_dict": {},
            "epoch": 0,
            "loss": 0.0,
        },
        ckpt,
    )

    pred = LoadedCheckpointPredictor(cfg, str(ckpt), device="cpu")
    n_features = 4
    X = np.random.default_rng(0).normal(size=(40, n_features)).astype("float32")
    y = np.random.default_rng(1).normal(size=40).astype("float32")
    split = Split(
        repeat=0,
        fold=0,
        train_idx=np.arange(30),
        val_idx=np.array([], int),
        test_idx=np.arange(30, 40),
        split_type="iid",
    )
    tb = batch_from_split(X, y, split.train_idx, split.test_idx, device="cpu")
    q = pred.predict(X, y, split, tb)
    assert q.shape == (10, cfg.num_quantiles)
    assert np.isfinite(q).all()
