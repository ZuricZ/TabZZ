"""Per-dataset real-data finetuning of the regression model (Real-TabPFN style).

Given one real task's train/validation rows, this runs a short LoRA-CRPS
finetuning loop and returns the best model by validation CRPS. Each step draws a
fresh in-context (context, target) partition of the *training* rows and
backpropagates CRPS through :meth:`TabICLModel.forward_train`; validation CRPS
(context = all train rows, targets = val rows) drives early stopping.

Only the training and validation rows are ever touched here — the test split is
untouched until final scoring, and the dev/held-out task partition keeps the
finetuning schedule itself from being tuned on reported tasks.
"""

import copy
from dataclasses import dataclass, replace

import numpy as np
import torch

from tabzz.adapters.tabicl_model import TabICLModel
from tabzz.config.base import ModelConfig
from tabzz.eval.tabarena.bridge import batch_from_split
from tabzz.losses.crps import CRPSLoss


@dataclass
class FinetuneConfig:
    """Hyperparameters for per-dataset real-data finetuning.

    Attributes:
        max_steps: Maximum optimizer steps.
        lr: AdamW learning rate.
        context_frac: Fraction of train rows used as the in-context context each
            step (the remainder are prediction targets).
        eval_every: Validation-CRPS check cadence, in steps.
        patience: Early-stop after this many checks without val improvement.
        grad_clip: Max gradient norm.
        min_train_rows: Below this many train rows, skip finetuning (too little
            signal); the caller falls back to the un-finetuned model.
    """

    max_steps: int = 200
    lr: float = 1e-4
    context_frac: float = 0.7
    eval_every: int = 10
    patience: int = 5
    grad_clip: float = 1.0
    min_train_rows: int = 16


def _val_crps(
    model: TabICLModel,
    loss_fn: CRPSLoss,
    X_num: np.ndarray,
    y_std: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    device: str,
) -> float:
    """Validation CRPS with all train rows as context and val rows as targets."""
    model.eval()
    with torch.no_grad():
        batch = batch_from_split(X_num, y_std, train_idx, val_idx, device=device)
        q = model.forward_train(batch)
        return float(loss_fn(q, batch).mean().item())


def finetune_on_task(
    model_cfg: ModelConfig,
    X_num: np.ndarray,
    y_std: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    device: str = "cpu",
    cfg: FinetuneConfig | None = None,
    generator: torch.Generator | None = None,
) -> TabICLModel:
    """Finetune a fresh regression model on one task; return the best-by-val model.

    Args:
        model_cfg: Model configuration (task is forced to "regression").
        X_num: Numeric feature matrix (n_rows, n_features).
        y_std: Standardized target (n_rows,).
        train_idx: Training row indices.
        val_idx: Validation row indices (used for early stopping).
        device: Torch device string.
        cfg: Finetuning hyperparameters. Defaults to :class:`FinetuneConfig`.
        generator: Torch RNG for the per-step context/target partition.

    Returns:
        A :class:`TabICLModel` restored to its best validation-CRPS state.
    """
    cfg = cfg or FinetuneConfig()
    generator = generator or torch.Generator().manual_seed(0)
    model_cfg = replace(model_cfg, task="regression")
    model = TabICLModel(model_cfg, device=device)
    loss_fn = CRPSLoss(num_quantiles=model_cfg.num_quantiles)

    train_idx = np.asarray(train_idx, dtype=int)
    n_train = len(train_idx)
    has_val = len(val_idx) > 0
    if n_train < cfg.min_train_rows:
        return model

    opt = torch.optim.AdamW(model.trainable_parameters(), lr=cfg.lr)
    n_ctx = max(2, int(round(n_train * cfg.context_frac)))
    n_ctx = min(n_ctx, n_train - 1)

    best_val = float("inf")
    best_state = copy.deepcopy(model.module.state_dict())
    since_improve = 0

    for step in range(cfg.max_steps):
        model.train()
        perm = train_idx[torch.randperm(n_train, generator=generator).numpy()]
        ctx_idx, tgt_idx = perm[:n_ctx], perm[n_ctx:]
        batch = batch_from_split(X_num, y_std, ctx_idx, tgt_idx, device=device)
        opt.zero_grad(set_to_none=True)
        q = model.forward_train(batch)
        loss = loss_fn(q, batch).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()

        if has_val and (step + 1) % cfg.eval_every == 0:
            val = _val_crps(model, loss_fn, X_num, y_std, train_idx, val_idx, device)
            if val < best_val - 1e-6:
                best_val = val
                best_state = copy.deepcopy(model.module.state_dict())
                since_improve = 0
            else:
                since_improve += 1
                if since_improve >= cfg.patience:
                    break

    if has_val:
        model.module.load_state_dict(best_state)
    return model
