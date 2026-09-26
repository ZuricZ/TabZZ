"""Per-split data preparation and model-side prediction strategies.

Two halves, in the order the runner uses them:

1. **Prep** — :func:`preprocess_split` (leakage-safe numeric/categorical encoding
   + target standardization, fit on train rows only) and :func:`batch_from_split`
   (pack a real ``(X, y)`` split into the ``SyntheticBatch`` the whole scoring
   path already speaks).
2. **Predict** — a :class:`Predictor` maps one prepared split to test quantiles.
   :class:`InContextPredictor` does a single forward pass through the released (or
   loaded) checkpoint; :class:`FinetunePredictor` real-data finetunes on the
   train/validation rows first (:func:`finetune_on_task`), then predicts.

The preprocessing is plain sklearn (not TabICL's internal pipeline) so it is
dependency-light and testable; it may differ slightly from the wrapper's own
preprocessing, which is acceptable for the finetuning path.
"""

import copy
from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np
import torch

from tabzz.adapters.tabicl_model import TabICLModel
from tabzz.config.base import ModelConfig
from tabzz.eval.tabarena.loader import Split
from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.losses.crps import CRPSLoss

# --- Prep: raw split -> tensors ---------------------------------------------


@dataclass(frozen=True)
class TargetStats:
    """Mean and std used to standardize (and invert) the target.

    Attributes:
        mean: Training-target mean.
        std: Training-target std (floored away from zero).
    """

    mean: float
    std: float

    def invert(self, y_std: np.ndarray) -> np.ndarray:
        """Map standardized targets back to the original scale.

        Args:
            y_std: Standardized targets.

        Returns:
            Targets on the original scale.
        """
        return y_std * self.std + self.mean


def preprocess_split(
    X: np.ndarray,
    y: np.ndarray,
    categorical_mask: np.ndarray,
    train_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, TargetStats]:
    """Fit preprocessing on train rows, transform all rows.

    Numeric columns are median-imputed and standardized; categorical columns are
    most-frequent-imputed and ordinal-encoded (unknown categories map to -1). The
    target is standardized by the training mean/std. All statistics are computed
    on ``train_idx`` only, so no test information leaks.

    Args:
        X: Raw feature matrix (n_rows, n_features); numeric or object columns.
        y: Raw continuous target (n_rows,).
        categorical_mask: Boolean mask (n_features,); True marks a categorical.
        train_idx: Row indices to fit statistics on.

    Returns:
        Tuple ``(X_num, y_std, stats)`` where ``X_num`` is float32
        (n_rows, n_features), ``y_std`` is float32 (n_rows,), and ``stats``
        carries the target mean/std.
    """
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import OrdinalEncoder, StandardScaler

    n_rows, n_features = X.shape
    cat_mask = np.asarray(categorical_mask, dtype=bool)
    X_num = np.zeros((n_rows, n_features), dtype=np.float64)
    Xtr = X[train_idx]

    for j in range(n_features):
        col = X[:, j : j + 1]
        col_tr = Xtr[:, j : j + 1]
        if cat_mask[j]:
            imp = SimpleImputer(strategy="most_frequent")
            enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            imp.fit(col_tr.astype(object))
            enc.fit(imp.transform(col_tr.astype(object)))
            X_num[:, j : j + 1] = enc.transform(imp.transform(col.astype(object)))
        else:
            col_f = col.astype(np.float64)
            col_tr_f = col_tr.astype(np.float64)
            imp = SimpleImputer(strategy="median")
            scl = StandardScaler()
            imp.fit(col_tr_f)
            scl.fit(imp.transform(col_tr_f))
            X_num[:, j : j + 1] = scl.transform(imp.transform(col_f))

    y = np.asarray(y, dtype=np.float64)
    mean = float(y[train_idx].mean())
    std = max(float(y[train_idx].std()), 1e-6)
    y_std = (y - mean) / std
    return X_num.astype(np.float32), y_std.astype(np.float32), TargetStats(mean, std)


def batch_from_split(
    X_num: np.ndarray,
    y_std: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    device: str = "cpu",
) -> SyntheticBatch:
    """Build a single-dataset regression batch (B=1) with train rows first.

    The train rows are laid out before the test rows, and ``train_sizes`` marks
    the boundary, so the batch obeys the ``train_sizes.min()`` split invariant.
    Every downstream scorer (RealTabICLRegressor, RegretBaseline, forward_train)
    already consumes a SyntheticBatch, so this reuses the whole scoring path.

    Args:
        X_num: Numeric feature matrix (n_rows, n_features), float.
        y_std: Standardized continuous target (n_rows,).
        train_idx: Row indices used as the in-context training rows.
        test_idx: Row indices used as the test rows (disjoint from train).
        device: Torch device string.

    Returns:
        A :class:`SyntheticBatch` with ``task="regression"`` and B=1.
    """
    train_idx = np.asarray(train_idx, dtype=int)
    test_idx = np.asarray(test_idx, dtype=int)
    order = np.concatenate([train_idx, test_idx])
    X = torch.as_tensor(X_num[order], dtype=torch.float32, device=device).unsqueeze(0)
    y = torch.as_tensor(y_std[order], dtype=torch.float32, device=device).unsqueeze(0)
    n_features = X_num.shape[1]
    seq_len = len(order)
    return SyntheticBatch(
        X=X,
        y=y,
        d=torch.tensor([n_features], dtype=torch.long, device=device),
        seq_lens=torch.tensor([seq_len], dtype=torch.long, device=device),
        train_sizes=torch.tensor([len(train_idx)], dtype=torch.long, device=device),
        task="regression",
    )


# --- Real-data finetuning ----------------------------------------------------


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

    Each step draws a fresh in-context (context, target) partition of the
    *training* rows and backpropagates CRPS; validation CRPS (context = all train
    rows, targets = val rows) drives early stopping. Only train/val rows are
    touched — the test split is untouched until final scoring.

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


# --- Prediction strategies ---------------------------------------------------


class Predictor(Protocol):
    """Strategy mapping one preprocessed split to test-row quantiles."""

    def predict(
        self,
        X_num: np.ndarray,
        y_std: np.ndarray,
        split: Split,
        test_batch: SyntheticBatch,
    ) -> np.ndarray:
        """Return test quantiles of shape (n_test, num_quantiles)."""
        ...


class InContextPredictor:
    """Wrap a :class:`RealTabICLRegressor` for single-pass in-context prediction.

    Args:
        regressor: A RealTabICLRegressor (released or checkpoint-loaded).
        max_context: If set, cap the in-context training rows the model
            conditions on to this many (deterministic subsample) to avoid OOM on
            large datasets. The reference GBDT still fits on the full train split,
            so it's an honest "bounded-context FM vs full-data GBDT" comparison.
    """

    def __init__(self, regressor, max_context: int | None = None) -> None:
        self.regressor = regressor
        self.max_context = max_context

    def predict(
        self,
        X_num: np.ndarray,
        y_std: np.ndarray,
        split: Split,
        test_batch: SyntheticBatch,
    ) -> np.ndarray:
        """Predict test quantiles by fitting the context on the train rows."""
        train_idx = split.train_idx
        if self.max_context is not None and len(train_idx) > self.max_context:
            rng = np.random.default_rng(1000 * int(split.repeat) + int(split.fold))
            train_idx = np.sort(rng.choice(train_idx, size=self.max_context, replace=False))
            test_batch = batch_from_split(
                X_num, y_std, train_idx, split.test_idx, device=str(test_batch.X.device)
            )
        return self.regressor.predict_quantiles(test_batch)[0]


class FinetunePredictor:
    """Real-data finetune per task, then predict test quantiles.

    Args:
        model_cfg: Model configuration (task forced to regression in finetuning).
        ft_cfg: Finetuning hyperparameters. Defaults to :class:`FinetuneConfig`.
        device: Torch device string.
        seed: RNG seed for the per-step context/target partition.
    """

    def __init__(
        self,
        model_cfg: ModelConfig,
        ft_cfg: FinetuneConfig | None = None,
        device: str = "cpu",
        seed: int = 0,
    ) -> None:
        self.model_cfg = model_cfg
        self.ft_cfg = ft_cfg or FinetuneConfig()
        self.device = device
        self.seed = seed

    def predict(
        self,
        X_num: np.ndarray,
        y_std: np.ndarray,
        split: Split,
        test_batch: SyntheticBatch,
    ) -> np.ndarray:
        """Finetune on (train, val), then predict test quantiles."""
        gen = torch.Generator().manual_seed(self.seed + int(split.repeat) * 31 + int(split.fold))
        model = finetune_on_task(
            self.model_cfg,
            X_num,
            y_std,
            split.train_idx,
            split.val_idx,
            device=self.device,
            cfg=self.ft_cfg,
            generator=gen,
        )
        model.eval()
        with torch.no_grad():
            q = model.forward_train(test_batch)  # (1, n_test, m)
        return q[0].detach().cpu().numpy()


def predict_in_chunks(model, batch: SyntheticBatch, max_test: int = 1024) -> torch.Tensor:
    """forward_train on one dataset, feeding at most ``max_test`` test rows per pass.

    Test rows attend only to the context rows, so each chunk (context + a slice of test
    rows) gives exactly the predictions of a single pass, at bounded memory. Wide eval sets
    (qsar_tid_11: 1024 features x ~4.6k test rows) otherwise run out of GPU memory.

    Args:
        model: A TabICLModel in eval mode.
        batch: One-dataset batch (B=1): context rows first, then test rows.
        max_test: Test rows per forward pass.

    Returns:
        (1, n_test, m) predicted quantiles.
    """
    n_tr = int(batch.train_sizes[0])
    n_te = batch.X.shape[1] - n_tr
    if n_te <= max_test:
        return model.forward_train(batch)
    outs = []
    for a in range(0, n_te, max_test):
        b = min(a + max_test, n_te)
        rows = torch.cat([torch.arange(n_tr), torch.arange(n_tr + a, n_tr + b)]).to(batch.X.device)
        sub = SyntheticBatch(
            X=batch.X[:, rows],
            y=batch.y[:, rows],
            d=batch.d,
            seq_lens=torch.full_like(batch.seq_lens, n_tr + b - a),
            train_sizes=batch.train_sizes,
            task=batch.task,
        )
        outs.append(model.forward_train(sub))
    return torch.cat(outs, dim=1)


class LoadedCheckpointPredictor:
    """Load a post-trained TabICL checkpoint and predict in-context.

    Rebuilds a TabICLModel from the given config (must match training, including
    lora_rank), loads the saved module state_dict, and predicts test quantiles
    via forward_train — the same path FinetunePredictor uses after finetuning.
    This avoids converting to TabICL's native checkpoint format.

    Args:
        model_cfg: Model config identical to the training config (arch + lora_rank).
        ckpt_path: Checkpoint written by save_checkpoint (model.module state).
        device: Torch device string.
    """

    def __init__(self, model_cfg: ModelConfig, ckpt_path: str, device: str = "cpu") -> None:
        self.model = TabICLModel(replace(model_cfg, task="regression"), device=device)
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
        self.model.module.load_state_dict(state["model_state_dict"])
        self.model.eval()

    def predict(
        self,
        X_num: np.ndarray,
        y_std: np.ndarray,
        split: Split,
        test_batch: SyntheticBatch,
    ) -> np.ndarray:
        """Predict test quantiles for one split."""
        with torch.no_grad():
            q = predict_in_chunks(self.model, test_batch)  # (1, n_test, m)
        return q[0].detach().cpu().numpy()
