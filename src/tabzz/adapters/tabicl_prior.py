from collections.abc import Callable

import numpy as np
import torch

# vendored TabICL import, only adapters/ may import from third_party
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

    def __init__(
        self,
        cfg: PriorConfig,
        device: str = "cpu",
        hp_filter: Callable[[dict], bool] | None = None,
        mix_probas: tuple[float, float] = (0.7, 0.3),
        max_hp_tries: int = 500,
    ) -> None:
        """Initialize the TabICLPrior adapter.

        Args:
            cfg: Prior configuration hyperparameters.
            device: Torch device string, e.g. "cpu" or "cuda".
            hp_filter: Optional rejection filter over upstream HP dicts, only
                regression. When None (default), HPs are drawn unfiltered via
                the upstream grouped sampler, matching prior behaviour exactly.
                When set, HPs are drawn one at a time and kept only if
                ``hp_filter(hp)`` is True (used by the settings-level cell
                priors to restrict a cell to a SCM-family/HP-bin region).
            mix_probas: (p_mlp, p_tree) SCM family selection probabilities
                passed through to ``generate_scm_dataset[_with_oracle]``.
            max_hp_tries: Rejection-sampling attempts (each drawing one HP
                dict) before giving up when ``hp_filter`` is set.
        """
        self.cfg = cfg
        self.device = device
        self.hp_filter = hp_filter
        self.mix_probas = mix_probas
        self.max_hp_tries = max_hp_tries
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
            (``RegretBaseline``, ``TabPFNRegretBaseline``), the oracle,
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

    def _draw_hps(self, n: int) -> list[dict]:
        """Upstream HP draws, rejection-filtered by ``hp_filter`` when set."""
        if self.hp_filter is None:
            return sample_upstream_hp_dicts(n, self.cfg.batch_size_per_gp, device="cpu")
        out: list[dict] = []
        for _ in range(self.max_hp_tries):
            out += [h for h in sample_upstream_hp_dicts(n, 1, device="cpu") if self.hp_filter(h)]
            if len(out) >= n:
                return out[:n]
        raise RuntimeError(
            f"hp_filter accepted {len(out)}/{n} HP draws in {self.max_hp_tries} tries"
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

            hps = self._draw_hps(batch_size)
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
                            hp_dict=hps[i],
                            seq_len=seq_len,
                            num_features=nf,
                            train_size=train_size,
                            max_features=cfg.max_features,
                            device=self.device,
                            n_oracle=cfg.oracle_samples,
                            info=info,
                            mix_probas=self.mix_probas,
                        )
                    else:
                        X, y, d = generate_scm_dataset(
                            hp_dict=hps[i],
                            seq_len=seq_len,
                            num_features=nf,
                            train_size=train_size,
                            max_features=cfg.max_features,
                            max_classes=cfg.max_classes,
                            device=self.device,
                            task="regression",
                            allow_tree=True,
                            mix_probas=self.mix_probas,
                        )
                    if not is_degenerate(X, y, train_size, cfg.min_target_std, "regression"):
                        break
                    if attempt < cfg.max_resample:
                        rejected += 1
                        hps[i] = self._draw_hps(1)[0]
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
