import torch

from tabzz.config.base import ModelConfig
from tabzz.adapters.tabicl_model import TabICLModel
from tabzz.interfaces.dataset import SyntheticBatch


def _batch(B=2, T=16, H=4, train=8):
    return SyntheticBatch(
        X=torch.randn(B, T, H),
        y=torch.randn(B, T),
        d=torch.full((B,), H, dtype=torch.long),
        seq_lens=torch.full((B,), T, dtype=torch.long),
        train_sizes=torch.full((B,), train, dtype=torch.long),
        task="regression",
    )


def test_decoupled_model_forward_returns_2m():
    cfg = ModelConfig.tiny()
    cfg.task = "regression"
    cfg.num_quantiles = 99
    cfg.decoupled_head = True
    model = TabICLModel(cfg, device="cpu")
    out = model.forward_train(_batch())
    # (B, test_size, 2 * num_quantiles); test_size = T - train = 8
    assert out.shape == (2, 8, 2 * 99)


def test_non_decoupled_model_unchanged():
    cfg = ModelConfig.tiny()
    cfg.task = "regression"
    cfg.num_quantiles = 99
    cfg.decoupled_head = False
    model = TabICLModel(cfg, device="cpu")
    out = model.forward_train(_batch())
    assert out.shape == (2, 8, 99)        # single monotone head


def test_decoupled_model_loss_backward_step():
    import torch
    from tabzz.losses.decoupled import DecoupledLoss

    cfg = ModelConfig.tiny()
    cfg.task = "regression"
    cfg.num_quantiles = 99
    cfg.decoupled_head = True
    model = TabICLModel(cfg, device="cpu")

    B, T, H, train = 2, 16, 4, 8
    batch = SyntheticBatch(
        X=torch.randn(B, T, H),
        y=torch.randn(B, T),
        d=torch.full((B,), H, dtype=torch.long),
        seq_lens=torch.full((B,), T, dtype=torch.long),
        train_sizes=torch.full((B,), train, dtype=torch.long),
        task="regression",
        f_signal=torch.randn(B, T),
    )
    loss_fn = DecoupledLoss(num_quantiles=99, num_conv_samples=16)
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=1e-3)

    pred = model.forward_train(batch)            # (B, test, 2*99)
    per = loss_fn(pred, batch)                   # (B,)
    assert per.shape == (B,)
    loss = per.mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    # at least one trainable parameter received a finite gradient
    grads = [p.grad for p in model.trainable_parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)
    opt.step()
