import numpy as np
import torch

# vendored TabICL import — only adapters/ may import from third_party
from tabicl.prior._dataset import PriorDataset

from tabzz.adapters.scm_factory import generate_scm_dataset, generate_scm_dataset_with_oracle
from tabzz.adapters.upstream_hp import sample_upstream_hp_dicts
from tabzz.config.base import PriorConfig
from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.interfaces.prior import Prior
from tabzz.priors.degenerate import is_degenerate
from tabzz.utils.seed import preserved_global_rng, seed_all, seed_globals_from


class TabICLPrior(Prior):
    """Adapter: wraps TabICL's synthetic dataset generator to the Prior interface.

    Classification (default) delegates to TabICL's ``PriorDataset.get_batch()``.
    Regression cannot use that path: ``PriorDataset`` always discretizes targets
    into classes (num_classes >= 2) and runs a class-balance sanity check whose
    retry loop is unbounded on small datasets. Instead, regression generates each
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
        self.last_hps: list[dict] = []
        self.last_rejection_rate: float = 0.0
        self.last_oracle_info: list[dict] = []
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

        Note:
            A regression dataset still degenerate after ``cfg.max_resample``
            retries is kept in the batch, not dropped (M10). It is masked out
            downstream only by references that expose ``last_valid``
            (``RegretBaseline``, ``TabPFNRegretBaseline``) — the oracle,
            progress and raw-loss-reward arms do not mask it.
        """
        if self.cfg.task == "regression":
            return self._sample_regression(batch_size, generator)

        # Route the generator through the global RNGs the vendored generator reads.
        seed_globals_from(generator)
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

        HPs are sampled as upstream (audit F6): one meta-draw per group of
        ``cfg.batch_size_per_gp`` datasets, then per-dataset draws from the
        returned sub-samplers, instead of every dataset using default HPs.
        Degenerate datasets (near-constant train target, audit F7) are
        rejected and resampled with a fresh HP draw, up to ``cfg.max_resample``
        times. One shared (seq_len, train_size) is drawn per batch; feature
        counts vary per dataset.

        Args:
            batch_size: Number of datasets to sample.
            generator: PyTorch RNG; drawn from to seed the global torch/numpy/
                random RNGs the vendored generators read.

        Returns:
            A SyntheticBatch with continuous float targets and task="regression".
        """
        cfg = self.cfg
        # Data generation must not leak into the caller's global RNG state
        # (audit F14): training randomness (e.g. dropout) must not depend on
        # what happened during prior sampling.
        with preserved_global_rng():
            seed_globals_from(generator)

            seq_len = cfg.max_seq_len
            train_frac = np.random.uniform(cfg.min_train_size, cfg.max_train_size)
            train_size = max(2, int(seq_len * train_frac))

            hps = sample_upstream_hp_dicts(batch_size, cfg.batch_size_per_gp, device="cpu")
            # Per-dataset seeds (audit F14): each dataset (and each rejection-loop
            # retry) depends only on its own seed, not on generation order.
            ds_seeds = torch.randint(0, 2**31 - 1, (batch_size,), generator=generator).tolist()
            X_list, y_list, d_list, o_list, info_list = [], [], [], [], []
            rejected = 0
            for i in range(batch_size):
                nf = int(np.random.randint(cfg.min_features, cfg.max_features + 1))
                for attempt in range(cfg.max_resample + 1):
                    seed_all(ds_seeds[i] + 1000 * attempt)
                    if cfg.oracle_samples:
                        info: dict = {}
                        X, y, d, y_orc = generate_scm_dataset_with_oracle(
                            hp_dict=hps[i], seq_len=seq_len, num_features=nf,
                            train_size=train_size, max_features=cfg.max_features,
                            device=self.device, n_oracle=cfg.oracle_samples, info=info,
                        )
                    else:
                        X, y, d = generate_scm_dataset(
                            hp_dict=hps[i], seq_len=seq_len, num_features=nf, train_size=train_size,
                            max_features=cfg.max_features, max_classes=cfg.max_classes,
                            device=self.device, task="regression", allow_tree=True,
                        )
                    if not is_degenerate(X, y, train_size, cfg.min_target_std, "regression"):
                        break
                    if attempt < cfg.max_resample:
                        rejected += 1
                        hps[i] = sample_upstream_hp_dicts(1, 1)[0]
                X_list.append(torch.nan_to_num(X))
                y_list.append(torch.nan_to_num(y))
                d_list.append(d)
                if cfg.oracle_samples:
                    o_list.append(y_orc)
                    info_list.append(info)
            self.last_hps = hps
            self.last_oracle_info = info_list
            self.last_rejection_rate = rejected / max(1, batch_size + rejected)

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
            y_oracle=torch.stack(o_list).to(self.device).float() if o_list else None,
        )
