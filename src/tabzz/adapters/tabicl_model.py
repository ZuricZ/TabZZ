import torch

# vendored TabICL import, only adapters/ may import from third_party
from tabicl._model.tabicl import TabICL
from torch import Tensor

from tabzz.adapters.tabicl_head import install_monotone_head
from tabzz.config.base import ModelConfig
from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.interfaces.model import Model

_PRETRAINED_CHECKPOINT = "tabicl-regressor-v2-20260212.ckpt"


def _load_pretrained_module(device: torch.device) -> TabICL:
    """Build a TabICL module from the released regressor checkpoint and load it.

    The checkpoint (downloaded/cached from the ``jingang/TabICL`` HF repo, the same
    source TabICL's sklearn wrapper uses) carries ``{"config", "state_dict"}``; the
    module is constructed from that config so the architecture matches exactly and
    the weights load with ``strict=True``.

    Args:
        device: Device to place the module on.

    Returns:
        The pretrained TabICL nn.Module (in eval mode until training toggles it).
    """
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo_id="jingang/TabICL", filename=_PRETRAINED_CHECKPOINT)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    module = TabICL(**ckpt["config"])
    module.load_state_dict(ckpt["state_dict"])
    return module.to(device)


class TabICLModel(Model):
    """Adapter: wraps TabICL's TabICL nn.Module to the Model interface.

    forward_train() passes the full (train+test) sequence to TabICL.forward()
    in training mode and returns test-row logits shaped (B, test_size, max_classes).

    Shape conventions (following the paper's notation):
        B = batch size (number of datasets)
        N = train rows (min across batch)
        M = test rows
        H = max_features
        C = max_classes
    """

    def __init__(self, cfg: ModelConfig, device: str = "cpu") -> None:
        """Initializes the TabICLModel with given config and device.

        Args:
            cfg: ModelConfig specifying architecture hyperparameters.
            device: Device string (e.g. "cpu" or "cuda").
        """
        self.device = torch.device(device)
        is_regression = cfg.task == "regression"
        self._is_regression = is_regression
        if getattr(cfg, "pretrained", False):
            # Post-train the real model: build from the released checkpoint's own
            # config (grouped col-embedder, native decoder head) and load its
            # weights exactly. The arch fields on cfg and monotone_head are ignored
            # here, the released architecture wins, and its feature grouping is
            # baked into the weights (so col_feature_group cannot be overridden).
            self.module = _load_pretrained_module(self.device)
        else:
            self.module = TabICL(
                max_classes=0 if is_regression else cfg.max_classes,
                num_quantiles=cfg.num_quantiles,
                embed_dim=cfg.embed_dim,
                col_num_blocks=cfg.col_num_blocks,
                col_nhead=cfg.col_nhead,
                col_num_inds=cfg.col_num_inds,
                # Disable feature grouping so that the per-dataset active-feature
                # count tensor d can be passed to forward_train().  Feature grouping
                # is incompatible with variable-feature training (d != None).
                col_feature_group=False,
                row_num_blocks=cfg.row_num_blocks,
                row_nhead=cfg.row_nhead,
                row_num_cls=cfg.row_num_cls,
                icl_num_blocks=cfg.icl_num_blocks,
                icl_nhead=cfg.icl_nhead,
                ff_factor=cfg.ff_factor,
                norm_first=cfg.norm_first,
            ).to(self.device)
            if is_regression and getattr(cfg, "monotone_head", True):
                install_monotone_head(self.module)
        # Grouped col-embedder (released model) rejects the per-dataset d tensor;
        # forward_train then forwards each dataset separately. Non-grouped models
        # (col_feature_group=False) take the whole batch with d in one pass.
        col_embedder = getattr(self.module, "col_embedder", None)
        self._grouped = bool(getattr(col_embedder, "feature_group", False))
        if cfg.lora_rank > 0:
            from tabzz.adapters.lora import apply_lora

            apply_lora(self.module, cfg.lora_rank, cfg.lora_alpha, cfg.lora_stages)
            self.module.to(self.device)  # LoRA A/B matrices are new; move them to device

        from tabzz.adapters.lora import set_trainable

        mode = (
            cfg.trainable
            if getattr(cfg, "trainable", "auto") != "auto"
            else ("lora" if cfg.lora_rank > 0 else "full")
        )
        set_trainable(self.module, mode)

    def forward_train(self, batch: SyntheticBatch) -> Tensor:
        """Forward pass returning test logits (B, test_size, max_classes).

        Always uses TabICL's training computation path (col_embedder in train
        mode), regardless of the module's current train/eval state. This
        avoids the InferenceManager's device-autodetect logic and is the
        correct path for gradient-based training.

        TabICL._train_forward() expects:
            X:       (B, T, H), full sequence (train + test)
            y_train: (B, N)   , train labels only
            d:       (B,)     , active features (None when all rows use H
                                  features, i.e., uniform feature count)

        Uses the minimum train_size across the batch to avoid any test-set
        leakage when datasets have variable train sizes.

        Args:
            batch: SyntheticBatch with X (B, T, H), y (B, T), d (B,),
                and train_sizes (B,).

        Returns:
            Logits of shape (B, test_size, max_classes).
        """
        X = batch.X.to(self.device)  # (B, T, H)
        y = batch.y.to(self.device)
        if self._is_regression:
            y = y.float()  # y_encoder expects Float for regression
        d = batch.d.to(self.device)  # (B,)
        train_size = int(batch.train_sizes.min().item())
        y_train = y[:, :train_size]  # (B, N)
        # Force training path: saves/restores the module's training flag so
        # callers can still use module.eval() to disable dropout after inference.
        was_training = self.module.training
        self.module.train()
        try:
            if self._grouped:
                # The released model groups columns and rejects the per-dataset d
                # tensor. Datasets in a batch have different real feature counts
                # (padded to a common H), so forward each on its own real features
                # (d=None) and stack, a B-way loop, but B is small.
                outs = [
                    self.module._train_forward(
                        X[i : i + 1, :, : int(d[i].item())], y_train[i : i + 1], d=None
                    )
                    for i in range(X.shape[0])
                ]
                out = torch.cat(outs, dim=0)  # (B, test_size, C)
            else:
                out = self.module._train_forward(X, y_train, d=d)  # (B, test_size, C)
        finally:
            if not was_training:
                self.module.eval()
        return out

    def parameters(self):
        """Returns the underlying module's parameters.

        Returns:
            Iterator over model parameters.
        """
        return self.module.parameters()

    def trainable_parameters(self):
        """Returns only parameters with requires_grad=True.

        This is the correct way to get LoRA-only parameters after apply_lora():
        apply_lora() freezes all base weights and sets requires_grad=False on them,
        leaving only the LoRA A/B matrices trainable. Use this for the optimizer
        in the unified training scheme.

        Always use this to build the optimizer, it correctly handles both cases:
        - LoRA applied (lora_rank > 0): returns only A/B matrices; base weights frozen.
        - No LoRA (lora_rank == 0): returns all params with requires_grad=True (any
          TabICL-internal frozen params are automatically excluded).

        Returns:
            Iterator over parameters with requires_grad=True.
        """
        return (p for p in self.module.parameters() if p.requires_grad)

    def train(self):
        """Sets the underlying module to training mode."""
        self.module.train()

    def eval(self):
        """Sets the underlying module to evaluation mode."""
        self.module.eval()
