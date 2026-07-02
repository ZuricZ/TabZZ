import random

import numpy as np
import torch

# vendored TabICL import — only adapters/ may import from third_party
from tabicl.prior._dataset import PriorDataset

from tabzz.adapters.scm_factory import generate_scm_dataset
from tabzz.config.base import PriorConfig
from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.interfaces.prior import Prior


def _seed_globals_from(generator: torch.Generator) -> None:
    """Draw a fresh seed from ``generator`` and stamp it onto every global RNG.

    The vendored TabICL SCM generators read the *global* torch, numpy, and
    Python ``random`` RNGs (see MLPSCM's ``random.randint`` usage) rather than
    accepting a Generator, so reproducibility must be routed through the globals.
    Drawing the seed *from* the generator — instead of its constant
    ``initial_seed()`` — advances the stream, so consecutive calls yield
    different batches while a whole run stays reproducible from the generator's
    original seed. Full reproducibility holds for the MLP/classification paths;
    regression's optional TreeSCM datasets fit sklearn trees with ``n_jobs=-1``
    and remain nondeterministic regardless of seeding.

    Args:
        generator: The per-run torch Generator; consumed (advanced) by one draw.
    """
    seed = int(torch.randint(0, 2**63 - 1, (1,), generator=generator).item())
    torch.manual_seed(seed)
    # numpy and Python's random require a seed in [0, 2**32 - 1]; the torch draw
    # is 63-bit, so mask to the low 32 bits to fit their API.
    seed32 = seed & 0xFFFFFFFF
    np.random.seed(seed32)
    random.seed(seed32)


class TabICLPrior(Prior):
    """Adapter: wraps TabICL's synthetic dataset generator to the Prior interface.

    Classification (default) delegates to TabICL's ``PriorDataset.get_batch()``.
    Regression cannot use that path: ``PriorDataset`` always discretizes targets
    into classes (num_classes >= 2) and runs a class-balance sanity check that
    can spin forever on small datasets. Instead, regression generates each
    dataset via :func:`generate_scm_dataset` with ``task="regression"`` (num_classes=0,
    continuous targets, tree+mlp mix), which is bounded and emits float targets.
    """

    def __init__(self, cfg: PriorConfig, device: str = "cpu") -> None:
        """Initialize the TabICLPrior adapter.

        Args:
            cfg: Prior configuration hyperparameters.
            device: Torch device string, e.g. "cpu" or "cuda".
        """
        self.cfg = cfg
        self.device = device
        self.batch_size = cfg.batch_size
        self._dataset: PriorDataset | None = None
        if cfg.task != "regression":
            self._dataset = PriorDataset(
                prior_type=cfg.prior_type,
                batch_size=cfg.batch_size,
                batch_size_per_gp=cfg.batch_size_per_gp,
                min_features=cfg.min_features,
                max_features=cfg.max_features,
                max_classes=cfg.max_classes,
                max_seq_len=cfg.max_seq_len,
                min_train_size=cfg.min_train_size,
                max_train_size=cfg.max_train_size,
                device=device,
            )

    def sample(self, batch_size: int, *, generator: torch.Generator) -> SyntheticBatch:
        """Sample a batch of synthetic datasets from the TabICL prior.

        Args:
            batch_size: Number of datasets to sample.
            generator: PyTorch random number generator for reproducibility.

        Returns:
            A SyntheticBatch with tensors of shape (batch_size, T, H). Targets
            are continuous float for regression, long class labels otherwise.
        """
        if self.cfg.task == "regression":
            return self._sample_regression(batch_size, generator)

        # Route the generator through the global RNGs the vendored generator reads.
        _seed_globals_from(generator)
        X, y, d, seq_lens, train_sizes = self._dataset.get_batch(batch_size)
        return SyntheticBatch(
            X=X.float(),
            y=y.long(),
            d=d.long(),
            seq_lens=seq_lens.long(),
            train_sizes=train_sizes.long(),
        )

    def _sample_regression(self, batch_size: int, generator: torch.Generator) -> SyntheticBatch:
        """Generate a regression batch via per-dataset generate_scm_dataset.

        TabICLPrior is non-learnable, so every dataset uses default HPs
        (``hp_dict={}``). One shared (seq_len, train_size) is drawn per batch;
        feature counts vary per dataset.

        Args:
            batch_size: Number of datasets to sample.
            generator: PyTorch RNG; drawn from to seed the global torch/numpy/
                random RNGs the vendored generators read.

        Returns:
            A SyntheticBatch with continuous float targets and task="regression".
        """
        cfg = self.cfg
        _seed_globals_from(generator)

        seq_len = cfg.max_seq_len
        train_frac = np.random.uniform(cfg.min_train_size, cfg.max_train_size)
        train_size = max(2, int(seq_len * train_frac))

        X_list, y_list, d_list = [], [], []
        for _ in range(batch_size):
            nf = int(np.random.randint(cfg.min_features, cfg.max_features + 1))
            X, y, d = generate_scm_dataset(
                hp_dict={},
                seq_len=seq_len,
                num_features=nf,
                train_size=train_size,
                max_features=cfg.max_features,
                max_classes=cfg.max_classes,
                device=self.device,
                task="regression",
                allow_tree=True,
            )
            X_list.append(X)
            y_list.append(y)
            d_list.append(d)

        X = torch.stack(X_list).to(self.device)
        y = torch.stack(y_list).to(self.device)
        d = torch.stack(d_list).to(self.device)
        seq_lens = torch.full((batch_size,), seq_len, dtype=torch.long, device=self.device)
        train_sizes = torch.full((batch_size,), train_size, dtype=torch.long, device=self.device)
        return SyntheticBatch(
            X=X.float(),
            y=y.float(),
            d=d.long(),
            seq_lens=seq_lens,
            train_sizes=train_sizes,
            task="regression",
        )
