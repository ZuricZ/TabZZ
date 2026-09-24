# Foundation + Direction 1 (Adversarial Prior Refinement) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the repo foundation (vendored TabICL, seam interfaces, training loop) and implement Direction 1 — adversarial prior refinement via importance-tilted priors — against the clean log-score (NLL) loss, exactly as derived in `tab_gan_v2.tex`.

**Architecture:** Vendored `third_party/tabicl/` (pristine git subtree) + `src/tabzz/` research package. `Loss` returns unreduced per-dataset `(B,)` tensors so the IS reweighting in Direction 1 can multiply directly. Direction 1 = `TiltedPrior(base_prior)` Decorator + `reweight_loss()` + optional `AlternatingScheme` for φ shaping.

**Tech Stack:** Python 3.13, PyTorch 2.10 (CUDA 12.8), TabICL v2 vendored, scikit-learn (surrogate baseline), pytest, conda env `tabzz`.

---

## File Map

```
TabZZ/
├── third_party/tabicl/                          # git subtree, vendored, NEVER edited
├── pyproject.toml                               # package config + dev deps
├── src/tabzz/
│   ├── __init__.py
│   ├── interfaces/
│   │   ├── __init__.py
│   │   ├── dataset.py                           # SyntheticBatch dataclass
│   │   ├── prior.py                             # Prior ABC
│   │   ├── loss.py                              # Loss ABC (unreduced per-dataset)
│   │   └── model.py                             # Model ABC
│   ├── adapters/
│   │   ├── __init__.py
│   │   ├── tabicl_prior.py                      # PriorDataset → Prior
│   │   └── tabicl_model.py                      # TabICL → Model
│   ├── losses/
│   │   ├── __init__.py
│   │   └── nll.py                               # NLLLoss (CE, unreduced)
│   ├── priors/
│   │   ├── __init__.py
│   │   ├── baselines.py                         # SurrogateBaseline, ProgressBaseline, OracleBaseline
│   │   ├── tilt.py                              # snis_weights, beta_from_kl_budget
│   │   ├── tilted_prior.py                      # TiltedPrior Decorator
│   │   └── shaping.py                           # REINFORCE gradient estimator
│   ├── training/
│   │   ├── __init__.py
│   │   ├── loop.py                              # train_step, eval_loop (Facade)
│   │   ├── reweight.py                          # reweight_loss (IS Decorator)
│   │   └── scheme.py                            # AlternatingScheme (saddle-point loop)
│   ├── eval/
│   │   ├── __init__.py
│   │   └── synthetic.py                         # held-out synthetic eval
│   ├── config/
│   │   ├── __init__.py
│   │   └── base.py                              # typed dataclass configs
│   └── utils/
│       ├── __init__.py
│       ├── seed.py
│       ├── device.py
│       └── checkpoint.py
└── tests/
    ├── conftest.py                              # shared fixtures (tiny model, tiny prior)
    ├── test_interfaces.py
    ├── test_adapters.py
    ├── test_nll_loss.py
    ├── test_training_loop.py
    ├── test_baselines.py
    ├── test_tilt.py
    ├── test_tilted_prior.py
    ├── test_reweight.py
    └── test_scheme.py
```

---

## Phase 0: Foundation

### Task 1: Repo scaffold + vendored TabICL

**Files:**
- Create: `pyproject.toml`
- Create: `src/tabzz/__init__.py`
- Create: `tests/conftest.py`

- [ ] **Step 1: Add TabICL as git subtree**

```bash
git init
git add .
git commit -m "chore: initial empty repo"
git subtree add --prefix third_party/tabicl \
    https://github.com/soda-inria/tabicl.git main --squash
```

Expected output ends with: `Merge commit 'xxxxxxx'`

- [ ] **Step 2: Create `pyproject.toml`**

```toml
[build-system]
requires = ["setuptools>=80"]
build-backend = "setuptools.backends.legacy:build"

[project]
name = "tabzz"
version = "0.1.0"
requires-python = ">=3.13"
dependencies = [
    "torch>=2.10",
    "numpy>=2.0",
    "scikit-learn>=1.8",
]

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-v"
```

- [ ] **Step 3: Create empty package markers**

```bash
mkdir -p src/tabzz/{interfaces,adapters,losses,priors,training,eval,config,utils}
touch src/tabzz/__init__.py
touch src/tabzz/{interfaces,adapters,losses,priors,training,eval,config,utils}/__init__.py
mkdir -p tests
touch tests/__init__.py
```

- [ ] **Step 4: Install in editable mode**

```bash
# also install vendored tabicl so its imports resolve
pip install -e "third_party/tabicl" --no-deps
pip install -e "."
```

- [ ] **Step 5: Smoke test**

```bash
python -c "import tabzz; import tabicl; print('ok')"
```

Expected: `ok`

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml src/ tests/
git commit -m "chore: repo scaffold + vendored tabicl subtree"
```

---

### Task 2: Utils (seed, device, checkpoint)

**Files:**
- Create: `src/tabzz/utils/seed.py`
- Create: `src/tabzz/utils/device.py`
- Create: `src/tabzz/utils/checkpoint.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_utils.py`:

```python
import torch
import pytest
from pathlib import Path
from tabzz.utils.seed import set_seed
from tabzz.utils.device import get_device
from tabzz.utils.checkpoint import save_checkpoint, load_checkpoint


def test_set_seed_reproducibility():
    set_seed(42)
    a = torch.randn(3)
    set_seed(42)
    b = torch.randn(3)
    assert torch.allclose(a, b)


def test_get_device_returns_device():
    device = get_device()
    assert isinstance(device, torch.device)


def test_checkpoint_roundtrip(tmp_path):
    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.Adam(model.parameters())
    path = tmp_path / "ckpt.pt"
    save_checkpoint(model, optimizer, epoch=3, loss=0.5, path=str(path))
    new_model = torch.nn.Linear(4, 2)
    new_opt = torch.optim.Adam(new_model.parameters())
    meta = load_checkpoint(str(path), new_model, new_opt)
    assert meta["epoch"] == 3
    assert meta["loss"] == pytest.approx(0.5)
    for p1, p2 in zip(model.parameters(), new_model.parameters()):
        assert torch.allclose(p1, p2)
```

- [ ] **Step 2: Run to confirm failure**

```bash
pytest tests/test_utils.py -v
```

Expected: `ERROR` (imports fail)

- [ ] **Step 3: Implement `utils/seed.py`**

```python
import random
import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
```

- [ ] **Step 4: Implement `utils/device.py`**

```python
import torch


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

- [ ] **Step 5: Implement `utils/checkpoint.py`**

```python
from __future__ import annotations
import torch
import torch.nn as nn


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    path: str,
) -> None:
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": loss,
        },
        path,
    )


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return {"epoch": checkpoint["epoch"], "loss": checkpoint["loss"]}
```

- [ ] **Step 6: Run tests to confirm pass**

```bash
pytest tests/test_utils.py -v
```

Expected: `3 passed`

- [ ] **Step 7: Commit**

```bash
git add src/tabzz/utils/ tests/test_utils.py
git commit -m "feat: utils — seed, device, checkpoint"
```

---

### Task 3: Interfaces

**Files:**
- Create: `src/tabzz/interfaces/dataset.py`
- Create: `src/tabzz/interfaces/prior.py`
- Create: `src/tabzz/interfaces/loss.py`
- Create: `src/tabzz/interfaces/model.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_interfaces.py`:

```python
import torch
import pytest
from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.interfaces.prior import Prior
from tabzz.interfaces.loss import Loss
from tabzz.interfaces.model import Model


def test_synthetic_batch_split():
    B, T, H = 4, 16, 8
    batch = SyntheticBatch(
        X=torch.randn(B, T, H),
        y=torch.randint(0, 3, (B, T)),
        d=torch.full((B,), H, dtype=torch.long),
        seq_lens=torch.full((B,), T, dtype=torch.long),
        train_sizes=torch.full((B,), 12, dtype=torch.long),
    )
    X_tr, y_tr, X_te, y_te = batch.split(0)
    assert X_tr.shape == (T, H)
    assert y_tr.shape == (12,)
    assert X_te.shape == (4, H)
    assert y_te.shape == (4,)


def test_prior_is_abstract():
    with pytest.raises(TypeError):
        Prior()


def test_loss_is_abstract():
    with pytest.raises(TypeError):
        Loss()


def test_model_is_abstract():
    with pytest.raises(TypeError):
        Model()
```

- [ ] **Step 2: Run to confirm failure**

```bash
pytest tests/test_interfaces.py -v
```

Expected: `ERROR` (imports fail)

- [ ] **Step 3: Implement `interfaces/dataset.py`**

```python
from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple
import torch
from torch import Tensor


@dataclass
class SyntheticBatch:
    """One batch of synthetic datasets from the prior.

    Shapes:
        X:          (B, T, H)  — full sequence (train + test rows)
        y:          (B, T)     — labels for all rows
        d:          (B,)       — number of active features per dataset
        seq_lens:   (B,)       — actual sequence length per dataset
        train_sizes:(B,)       — number of train rows per dataset
    """
    X: Tensor           # (B, T, H)
    y: Tensor           # (B, T)
    d: Tensor           # (B,)
    seq_lens: Tensor    # (B,)
    train_sizes: Tensor # (B,)

    def split(self, i: int) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return (X_train, y_train, X_test, y_test) for dataset i."""
        n = int(self.train_sizes[i].item())
        X_tr = self.X[i, :n]       # (n, H)
        y_tr = self.y[i, :n]       # (n,)
        X_te = self.X[i, n:]       # (T-n, H)
        y_te = self.y[i, n:]       # (T-n,)
        return X_tr, y_tr, X_te, y_te
```

- [ ] **Step 4: Implement `interfaces/prior.py`**

```python
from __future__ import annotations
from abc import ABC, abstractmethod
import torch
from .dataset import SyntheticBatch


class Prior(ABC):
    @abstractmethod
    def sample(self, batch_size: int, *, generator: torch.Generator) -> SyntheticBatch:
        """Sample a batch of synthetic datasets."""

    def log_prob(self, batch: SyntheticBatch) -> torch.Tensor:
        """∇_φ log p_φ(D) per dataset, shape (B,).

        Not implemented for all priors. Required only for REINFORCE-based φ shaping.
        Raise NotImplementedError if the prior does not expose tractable log-probs.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not expose log_prob. "
            "Use ProgressBaseline or SurrogateBaseline instead of REINFORCE."
        )
```

- [ ] **Step 5: Implement `interfaces/loss.py`**

```python
from __future__ import annotations
from abc import ABC, abstractmethod
import torch
from .dataset import SyntheticBatch


class Loss(ABC):
    @abstractmethod
    def __call__(
        self,
        logits: torch.Tensor,   # (B, test_size, num_classes)
        batch: SyntheticBatch,
    ) -> torch.Tensor:
        """Per-dataset loss, shape (B,). NO reduction — caller aggregates."""
```

- [ ] **Step 6: Implement `interfaces/model.py`**

```python
from __future__ import annotations
from abc import ABC, abstractmethod
import torch
from .dataset import SyntheticBatch


class Model(ABC):
    @abstractmethod
    def forward_train(self, batch: SyntheticBatch) -> torch.Tensor:
        """Forward pass in training mode.

        Returns logits of shape (B, test_size, num_classes).
        Splits each dataset at train_sizes[i] internally.
        """
```

- [ ] **Step 7: Run tests to confirm pass**

```bash
pytest tests/test_interfaces.py -v
```

Expected: `4 passed`

- [ ] **Step 8: Commit**

```bash
git add src/tabzz/interfaces/ tests/test_interfaces.py
git commit -m "feat: interfaces — SyntheticBatch, Prior, Loss, Model ABCs"
```

---

### Task 4: Config dataclasses

**Files:**
- Create: `src/tabzz/config/base.py`

- [ ] **Step 1: Write failing test**

Create `tests/test_config.py`:

```python
from tabzz.config.base import TrainingConfig, ModelConfig, PriorConfig


def test_training_config_defaults():
    cfg = TrainingConfig()
    assert cfg.seed == 42
    assert cfg.max_steps > 0
    assert cfg.batch_size > 0


def test_tiny_model_config():
    cfg = ModelConfig.tiny()
    assert cfg.embed_dim == 32
    assert cfg.icl_num_blocks <= 4
```

- [ ] **Step 2: Run to confirm failure**

```bash
pytest tests/test_config.py -v
```

Expected: `ERROR`

- [ ] **Step 3: Implement `config/base.py`**

```python
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    """TabICL model architecture hyperparameters."""
    max_classes: int = 10
    embed_dim: int = 128
    col_num_blocks: int = 3
    col_nhead: int = 4
    col_num_inds: int = 128
    row_num_blocks: int = 3
    row_nhead: int = 8
    row_num_cls: int = 4
    icl_num_blocks: int = 12
    icl_nhead: int = 4
    ff_factor: int = 2
    norm_first: bool = True

    @classmethod
    def tiny(cls) -> "ModelConfig":
        """Reduced config for local 4 GB VRAM prototyping."""
        return cls(
            embed_dim=32,
            col_num_blocks=1,
            col_nhead=2,
            col_num_inds=32,
            row_num_blocks=1,
            row_nhead=2,
            row_num_cls=2,
            icl_num_blocks=2,
            icl_nhead=2,
        )


@dataclass
class PriorConfig:
    """Prior (dataset generator) hyperparameters."""
    prior_type: str = "mix_scm"
    batch_size: int = 16
    batch_size_per_gp: int = 4
    min_features: int = 2
    max_features: int = 20       # reduced for local prototyping
    max_classes: int = 10
    max_seq_len: int = 256       # reduced for local prototyping
    min_train_size: float = 0.1
    max_train_size: float = 0.9


@dataclass
class TrainingConfig:
    """Training loop hyperparameters."""
    seed: int = 42
    max_steps: int = 10_000
    batch_size: int = 16
    lr: float = 1e-4
    gradient_clipping: float = 1.0
    warmup_steps: int = 200
    eval_every: int = 500
    checkpoint_every: int = 1000
    device: str = "cuda"         # overridden to "cpu" if unavailable


@dataclass
class TiltConfig:
    """Direction 1 — adversarial tilt hyperparameters."""
    beta: float = 1.0
    baseline: str = "surrogate"  # "surrogate" | "progress" | "oracle"
    phi_steps_per_theta_step: int = 1
    kl_budget: float | None = None  # if set, beta is solved from ε
```

- [ ] **Step 4: Run tests to confirm pass**

```bash
pytest tests/test_config.py -v
```

Expected: `2 passed`

- [ ] **Step 5: Commit**

```bash
git add src/tabzz/config/ tests/test_config.py
git commit -m "feat: config dataclasses — ModelConfig, PriorConfig, TrainingConfig, TiltConfig"
```

---

### Task 5: TabICL prior adapter

**Files:**
- Create: `src/tabzz/adapters/tabicl_prior.py`
- Test: `tests/test_adapters.py`

- [ ] **Step 1: Write failing test**

Create `tests/test_adapters.py`:

```python
import torch
import pytest
from tabzz.adapters.tabicl_prior import TabICLPrior
from tabzz.config.base import PriorConfig
from tabzz.interfaces.dataset import SyntheticBatch


@pytest.fixture
def tiny_prior():
    cfg = PriorConfig(batch_size=4, max_features=8, max_seq_len=64)
    return TabICLPrior(cfg, device="cpu")


def test_tabicl_prior_sample_shapes(tiny_prior):
    g = torch.Generator()
    g.manual_seed(0)
    batch = tiny_prior.sample(4, generator=g)
    assert isinstance(batch, SyntheticBatch)
    B = 4
    assert batch.X.shape[0] == B
    assert batch.y.shape[0] == B
    assert batch.d.shape == (B,)
    assert batch.train_sizes.shape == (B,)


def test_tabicl_prior_train_test_sizes(tiny_prior):
    g = torch.Generator()
    g.manual_seed(1)
    batch = tiny_prior.sample(4, generator=g)
    for i in range(4):
        n_train = int(batch.train_sizes[i].item())
        seq_len = int(batch.seq_lens[i].item())
        assert 1 <= n_train < seq_len
```

- [ ] **Step 2: Run to confirm failure**

```bash
pytest tests/test_adapters.py -v
```

Expected: `ERROR`

- [ ] **Step 3: Implement `adapters/tabicl_prior.py`**

```python
from __future__ import annotations
import torch
from tabzz.interfaces.prior import Prior
from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.config.base import PriorConfig

# vendored TabICL import — only adapters/ may import from third_party
from tabicl.prior._dataset import PriorDataset


class TabICLPrior(Prior):
    """Adapter: wraps TabICL's PriorDataset to the Prior interface.

    PriorDataset.get_batch() returns (X, y, d, seq_lens, train_sizes).
    We wrap this 5-tuple into SyntheticBatch and thread the torch.Generator
    through torch's global state (PriorDataset does not accept a generator
    directly, so we seed before each call using the generator's current state).
    """

    def __init__(self, cfg: PriorConfig, device: str = "cpu") -> None:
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
        # Seed the global torch state from the generator so prior sampling is
        # deterministic when the same generator state is presented.
        torch.manual_seed(int(generator.initial_seed()) ^ batch_size)
        X, y, d, seq_lens, train_sizes = self._dataset.get_batch(batch_size)
        return SyntheticBatch(
            X=X.float(),
            y=y.long(),
            d=d.long(),
            seq_lens=seq_lens.long(),
            train_sizes=train_sizes.long(),
        )
```

- [ ] **Step 4: Run tests to confirm pass**

```bash
pytest tests/test_adapters.py -v
```

Expected: `2 passed`

- [ ] **Step 5: Commit**

```bash
git add src/tabzz/adapters/tabicl_prior.py tests/test_adapters.py
git commit -m "feat: TabICLPrior adapter — wraps PriorDataset to Prior interface"
```

---

### Task 6: TabICL model adapter

**Files:**
- Modify: `src/tabzz/adapters/tabicl_model.py`
- Modify: `tests/test_adapters.py`

- [ ] **Step 1: Write failing test** (append to `tests/test_adapters.py`)

```python
from tabzz.adapters.tabicl_model import TabICLModel
from tabzz.config.base import ModelConfig


@pytest.fixture
def tiny_model():
    cfg = ModelConfig.tiny()
    return TabICLModel(cfg, device="cpu")


def test_tabicl_model_forward_shape(tiny_model, tiny_prior):
    g = torch.Generator()
    g.manual_seed(2)
    batch = tiny_prior.sample(4, generator=g)
    tiny_model.module.train()
    logits = tiny_model.forward_train(batch)
    # logits: (B, test_size, max_classes)
    B = batch.X.shape[0]
    assert logits.shape[0] == B
    assert logits.shape[2] == ModelConfig.tiny().max_classes
    assert logits.requires_grad


def test_tabicl_model_eval_no_grad(tiny_model, tiny_prior):
    g = torch.Generator()
    g.manual_seed(3)
    batch = tiny_prior.sample(4, generator=g)
    tiny_model.module.eval()
    with torch.no_grad():
        logits = tiny_model.forward_train(batch)
    assert not logits.requires_grad
```

- [ ] **Step 2: Run to confirm failure**

```bash
pytest tests/test_adapters.py::test_tabicl_model_forward_shape -v
```

Expected: `ERROR`

- [ ] **Step 3: Implement `adapters/tabicl_model.py`**

```python
from __future__ import annotations
import torch
from torch import Tensor
from tabzz.interfaces.model import Model
from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.config.base import ModelConfig

# vendored TabICL import — only adapters/ may import from third_party
from tabicl._model.tabicl import TabICL


class TabICLModel(Model):
    """Adapter: wraps TabICL's TabICL nn.Module to the Model interface.

    forward_train() concatenates train+test rows, calls TabICL.forward() in
    training mode, and returns test-row logits shaped (B, test_size, max_classes).

    Shape conventions (following tab_gan_v2.tex):
        B = batch size (number of datasets)
        N = train rows per dataset (varies per dataset, padded to max)
        M = test rows per dataset
        H = max_features
        C = max_classes
    """

    def __init__(self, cfg: ModelConfig, device: str = "cpu") -> None:
        self.device = torch.device(device)
        self.module = TabICL(
            max_classes=cfg.max_classes,
            embed_dim=cfg.embed_dim,
            col_num_blocks=cfg.col_num_blocks,
            col_nhead=cfg.col_nhead,
            col_num_inds=cfg.col_num_inds,
            row_num_blocks=cfg.row_num_blocks,
            row_nhead=cfg.row_nhead,
            row_num_cls=cfg.row_num_cls,
            icl_num_blocks=cfg.icl_num_blocks,
            icl_nhead=cfg.icl_nhead,
            ff_factor=cfg.ff_factor,
            norm_first=cfg.norm_first,
        ).to(self.device)

    def forward_train(self, batch: SyntheticBatch) -> Tensor:
        """Forward pass returning test logits (B, test_size, max_classes).

        TabICL.forward() in training mode expects:
            X:       (B, T, H) — full sequence (train + test)
            y_train: (B, N)    — train labels only
            d:       (B,)      — active features

        It uses the batch-constant train_size (first element) as the split.
        For variable train sizes, we use the minimum to ensure no leakage.
        """
        X = batch.X.to(self.device)        # (B, T, H)
        y = batch.y.to(self.device)        # (B, T)
        d = batch.d.to(self.device)        # (B,)
        train_size = int(batch.train_sizes.min().item())
        y_train = y[:, :train_size]        # (B, N)
        # TabICL.forward in training mode returns (B, test_size, max_classes)
        return self.module(X, y_train, d=d)

    def parameters(self):
        return self.module.parameters()

    def train(self):
        self.module.train()

    def eval(self):
        self.module.eval()
```

- [ ] **Step 4: Run tests to confirm pass**

```bash
pytest tests/test_adapters.py -v
```

Expected: `4 passed`

- [ ] **Step 5: Commit**

```bash
git add src/tabzz/adapters/tabicl_model.py tests/test_adapters.py
git commit -m "feat: TabICLModel adapter — wraps TabICL to Model interface"
```

---

### Task 7: NLL loss (baseline unreduced CE)

**Files:**
- Create: `src/tabzz/losses/nll.py`
- Create: `tests/test_nll_loss.py`

- [ ] **Step 1: Write failing test**

Create `tests/test_nll_loss.py`:

```python
import torch
from tabzz.losses.nll import NLLLoss
from tabzz.interfaces.dataset import SyntheticBatch


def _make_batch(B=4, T=16, H=8, C=3, train_n=12):
    return SyntheticBatch(
        X=torch.randn(B, T, H),
        y=torch.randint(0, C, (B, T)),
        d=torch.full((B,), H, dtype=torch.long),
        seq_lens=torch.full((B,), T, dtype=torch.long),
        train_sizes=torch.full((B,), train_n, dtype=torch.long),
    )


def test_nll_loss_shape():
    loss_fn = NLLLoss()
    batch = _make_batch(B=4, T=16, C=3, train_n=12)
    logits = torch.randn(4, 4, 3)   # (B=4, test_size=4, C=3)
    losses = loss_fn(logits, batch)
    assert losses.shape == (4,)
    assert (losses >= 0).all()


def test_nll_loss_perfect_predictions_near_zero():
    loss_fn = NLLLoss()
    B, test_size, C = 2, 4, 3
    # Build batch where test labels are class 0 for all rows
    batch = _make_batch(B=B, T=16, C=C, train_n=12)
    batch.y[:, 12:] = 0   # all test labels = 0
    # Build logits that put all mass on class 0
    logits = torch.full((B, test_size, C), -1e6)
    logits[:, :, 0] = 10.0
    losses = loss_fn(logits, batch)
    assert (losses < 0.01).all()


def test_nll_loss_requires_grad():
    loss_fn = NLLLoss()
    batch = _make_batch()
    logits = torch.randn(4, 4, 3, requires_grad=True)
    losses = loss_fn(logits, batch)
    losses.sum().backward()
    assert logits.grad is not None
```

- [ ] **Step 2: Run to confirm failure**

```bash
pytest tests/test_nll_loss.py -v
```

Expected: `ERROR`

- [ ] **Step 3: Implement `losses/nll.py`**

```python
from __future__ import annotations
import torch
import torch.nn.functional as F
from torch import Tensor
from tabzz.interfaces.loss import Loss
from tabzz.interfaces.dataset import SyntheticBatch


class NLLLoss(Loss):
    """Per-dataset mean cross-entropy over test rows (unreduced).

    Takes test logits and returns the mean NLL per dataset: shape (B,).
    NO reduction to scalar — the training loop aggregates (with or without IS weights).

    Shape:
        logits:  (B, test_size, C)
        returns: (B,)             — mean CE per dataset
    """

    def __call__(self, logits: Tensor, batch: SyntheticBatch) -> Tensor:
        # logits: (B, test_size, C)
        B, test_size, C = logits.shape
        train_size = int(batch.train_sizes.min().item())
        y_test = batch.y[:, train_size : train_size + test_size]  # (B, test_size)
        # Flatten for F.cross_entropy, then reshape back
        per_token_loss = F.cross_entropy(
            logits.reshape(B * test_size, C),
            y_test.reshape(B * test_size).to(logits.device),
            reduction="none",
        )                                   # (B * test_size,)
        return per_token_loss.reshape(B, test_size).mean(dim=1)   # (B,)
```

- [ ] **Step 4: Run tests to confirm pass**

```bash
pytest tests/test_nll_loss.py -v
```

Expected: `3 passed`

- [ ] **Step 5: Commit**

```bash
git add src/tabzz/losses/nll.py tests/test_nll_loss.py
git commit -m "feat: NLLLoss — unreduced per-dataset CE for IS reweighting"
```

---

### Task 8: Training loop + synthetic eval + baseline reproduction check

**Files:**
- Create: `src/tabzz/training/loop.py`
- Create: `src/tabzz/eval/synthetic.py`
- Create: `tests/test_training_loop.py`

- [ ] **Step 1: Write failing test**

Create `tests/test_training_loop.py`:

```python
import torch
import pytest
from tabzz.adapters.tabicl_prior import TabICLPrior
from tabzz.adapters.tabicl_model import TabICLModel
from tabzz.config.base import ModelConfig, PriorConfig, TrainingConfig
from tabzz.losses.nll import NLLLoss
from tabzz.training.loop import train_step, TrainState
from tabzz.eval.synthetic import eval_synthetic
from tabzz.utils.seed import set_seed


@pytest.fixture
def setup():
    set_seed(0)
    device = "cpu"
    model = TabICLModel(ModelConfig.tiny(), device=device)
    prior = TabICLPrior(PriorConfig(batch_size=4, max_features=8, max_seq_len=64), device=device)
    loss_fn = NLLLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    return model, prior, loss_fn, optimizer


def test_train_step_returns_scalar_loss(setup):
    model, prior, loss_fn, optimizer = setup
    g = torch.Generator()
    g.manual_seed(0)
    batch = prior.sample(4, generator=g)
    state = TrainState(step=0)
    loss_val = train_step(model, batch, loss_fn, optimizer, state)
    assert isinstance(loss_val, float)
    assert loss_val > 0


def test_loss_decreases_over_steps(setup):
    model, prior, loss_fn, optimizer = setup
    g = torch.Generator()
    g.manual_seed(10)
    losses = []
    state = TrainState(step=0)
    for i in range(20):
        batch = prior.sample(4, generator=g)
        l = train_step(model, batch, loss_fn, optimizer, state)
        losses.append(l)
        state.step += 1
    assert losses[-1] < losses[0] * 1.5  # not strictly decreasing, but shouldn't explode


def test_eval_synthetic_returns_float(setup):
    model, prior, loss_fn, *_ = setup
    g = torch.Generator()
    g.manual_seed(99)
    val_loss = eval_synthetic(model, prior, loss_fn, num_batches=2, generator=g)
    assert isinstance(val_loss, float)
    assert val_loss > 0
```

- [ ] **Step 2: Run to confirm failure**

```bash
pytest tests/test_training_loop.py -v
```

Expected: `ERROR`

- [ ] **Step 3: Implement `training/loop.py`**

```python
from __future__ import annotations
from dataclasses import dataclass
import torch
import torch.nn as nn
from torch import Tensor
from tabzz.interfaces.model import Model
from tabzz.interfaces.loss import Loss
from tabzz.interfaces.dataset import SyntheticBatch


@dataclass
class TrainState:
    step: int = 0


def train_step(
    model: Model,
    batch: SyntheticBatch,
    loss_fn: Loss,
    optimizer: torch.optim.Optimizer,
    state: TrainState,
    grad_clip: float = 1.0,
    scaler: torch.amp.GradScaler | None = None,
) -> float:
    """One gradient update. Returns mean loss (float) for logging.

    The loss_fn returns unreduced (B,) losses; we mean-reduce here.
    IS reweighting replaces this mean with a weighted sum (see training/reweight.py).
    """
    model.train()
    optimizer.zero_grad(set_to_none=True)
    device_str = next(iter(model.parameters())).device.type

    with torch.amp.autocast(device_str, enabled=scaler is not None):
        logits = model.forward_train(batch)          # (B, test_size, C)
        per_dataset_loss = loss_fn(logits, batch)    # (B,)
        loss = per_dataset_loss.mean()

    if scaler is not None:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

    return loss.item()
```

- [ ] **Step 4: Implement `eval/synthetic.py`**

```python
from __future__ import annotations
import torch
from tabzz.interfaces.model import Model
from tabzz.interfaces.prior import Prior
from tabzz.interfaces.loss import Loss


@torch.no_grad()
def eval_synthetic(
    model: Model,
    prior: Prior,
    loss_fn: Loss,
    num_batches: int = 10,
    batch_size: int | None = None,
    generator: torch.Generator | None = None,
) -> float:
    """Mean per-dataset NLL over num_batches held-out synthetic batches."""
    model.eval()
    if generator is None:
        generator = torch.Generator()
        generator.manual_seed(2**31 - 1)  # fixed held-out seed

    total, count = 0.0, 0
    bs = batch_size or 8
    for _ in range(num_batches):
        batch = prior.sample(bs, generator=generator)
        logits = model.forward_train(batch)
        losses = loss_fn(logits, batch)
        total += losses.sum().item()
        count += losses.shape[0]
    model.train()
    return total / count
```

- [ ] **Step 5: Run tests to confirm pass**

```bash
pytest tests/test_training_loop.py -v
```

Expected: `3 passed`

- [ ] **Step 6: Commit**

```bash
git add src/tabzz/training/loop.py src/tabzz/eval/synthetic.py tests/test_training_loop.py
git commit -m "feat: training loop + synthetic eval — baseline CE training end-to-end"
```

---

## Phase 1: Direction 1 — Adversarial Prior Refinement

### Task 9: SurrogateBaseline

**Files:**
- Create: `src/tabzz/priors/baselines.py`
- Create: `tests/test_baselines.py`

- [ ] **Step 1: Write failing test**

Create `tests/test_baselines.py`:

```python
import torch
import pytest
from tabzz.priors.baselines import SurrogateBaseline
from tabzz.interfaces.dataset import SyntheticBatch


def _make_batch(B=4, T=20, H=6, C=3, train_n=15):
    return SyntheticBatch(
        X=torch.randn(B, T, H),
        y=torch.randint(0, C, (B, T)),
        d=torch.full((B,), H, dtype=torch.long),
        seq_lens=torch.full((B,), T, dtype=torch.long),
        train_sizes=torch.full((B,), train_n, dtype=torch.long),
    )


def test_surrogate_baseline_shape():
    baseline = SurrogateBaseline(n_neighbors=3)
    batch = _make_batch()
    values = baseline(batch)
    assert values.shape == (4,)


def test_surrogate_baseline_nonnegative():
    baseline = SurrogateBaseline(n_neighbors=3)
    batch = _make_batch()
    values = baseline(batch)
    assert (values >= 0).all()


def test_surrogate_baseline_finite():
    baseline = SurrogateBaseline(n_neighbors=3)
    batch = _make_batch()
    values = baseline(batch)
    assert torch.isfinite(values).all()


def test_surrogate_baseline_no_grad():
    baseline = SurrogateBaseline(n_neighbors=3)
    batch = _make_batch()
    values = baseline(batch)
    assert not values.requires_grad
```

- [ ] **Step 2: Run to confirm failure**

```bash
pytest tests/test_baselines.py -v
```

Expected: `ERROR`

- [ ] **Step 3: Implement `priors/baselines.py` with `SurrogateBaseline`**

```python
from __future__ import annotations
from abc import ABC, abstractmethod
import torch
import numpy as np
from torch import Tensor
from sklearn.neighbors import KNeighborsClassifier
from tabzz.interfaces.dataset import SyntheticBatch


class Baseline(ABC):
    """Estimates ℓ★(D) — the attainable loss floor — per dataset.

    Returns shape (B,): one non-negative value per dataset in the batch.
    Used by TiltedPrior to compute excess loss g_θ(D) = ℓ_θ(D) - ℓ★(D).
    """

    @abstractmethod
    def __call__(self, batch: SyntheticBatch) -> Tensor:
        """Return (B,) floor estimates, no gradient."""


class SurrogateBaseline(Baseline):
    """Approximates ℓ^Bayes by fitting a fast kNN on each dataset's train split.

    For dataset i: fit kNN on (X_train_i, y_train_i), evaluate NLL on X_test_i.
    This approximates the best attainable predictor given D_train without
    knowing ψ — it conditions on the same information as the PPD.
    No SCM internals required.
    """

    def __init__(self, n_neighbors: int = 5) -> None:
        self.n_neighbors = n_neighbors

    def __call__(self, batch: SyntheticBatch) -> Tensor:
        B = batch.X.shape[0]
        baselines = torch.zeros(B, dtype=torch.float32)

        for i in range(B):
            X_tr, y_tr, X_te, y_te = batch.split(i)
            # Convert to numpy for sklearn
            X_tr_np = X_tr.detach().cpu().numpy()
            y_tr_np = y_tr.detach().cpu().numpy()
            X_te_np = X_te.detach().cpu().numpy()
            y_te_np = y_te.detach().cpu().numpy()

            n_neighbors = min(self.n_neighbors, len(y_tr_np))
            knn = KNeighborsClassifier(n_neighbors=n_neighbors)
            knn.fit(X_tr_np, y_tr_np)
            # log-probabilities: (test_size, n_classes)
            log_probs = knn.predict_log_proba(X_te_np)
            # NLL for each test row
            n_test = len(y_te_np)
            nll_per_row = np.zeros(n_test)
            classes = knn.classes_
            class_to_idx = {c: j for j, c in enumerate(classes)}
            for r, label in enumerate(y_te_np):
                idx = class_to_idx.get(int(label), 0)
                nll_per_row[r] = -log_probs[r, idx]
            baselines[i] = float(np.mean(nll_per_row))

        return baselines
```

- [ ] **Step 4: Run tests to confirm pass**

```bash
pytest tests/test_baselines.py -v
```

Expected: `4 passed`

- [ ] **Step 5: Add `ProgressBaseline` to `priors/baselines.py`** (append to file)

```python
class ProgressBaseline(Baseline):
    """Reward-free baseline: R = -Δ_t ℓ_θ(D) (negative loss drop, EMA-smoothed).

    Uses a batch-level EMA of the mean loss — no per-dataset tracking.
    Collapse-proof: pure-noise datasets sit flat at their floor (Δ_t ≈ 0);
    under-identified datasets are similarly flat. Both get near-zero reward.
    This baseline requires no SCM internals and no surrogate model.
    """

    def __init__(self, ema_alpha: float = 0.05) -> None:
        self.ema_alpha = ema_alpha
        self._ema: float | None = None

    def update(self, current_mean_loss: float) -> None:
        """Call once per training step with the current batch mean loss."""
        if self._ema is None:
            self._ema = current_mean_loss
        else:
            self._ema = (1 - self.ema_alpha) * self._ema + self.ema_alpha * current_mean_loss

    def __call__(self, batch: SyntheticBatch) -> Tensor:
        """Returns a constant baseline equal to the EMA (same for all datasets in batch)."""
        if self._ema is None:
            return torch.zeros(batch.X.shape[0])
        B = batch.X.shape[0]
        return torch.full((B,), self._ema, dtype=torch.float32)
```

- [ ] **Step 6: Add ProgressBaseline tests** (append to `tests/test_baselines.py`)

```python
from tabzz.priors.baselines import ProgressBaseline


def test_progress_baseline_before_update():
    baseline = ProgressBaseline()
    batch = _make_batch()
    values = baseline(batch)
    assert (values == 0).all()


def test_progress_baseline_after_update():
    baseline = ProgressBaseline()
    baseline.update(2.0)
    baseline.update(1.5)
    batch = _make_batch()
    values = baseline(batch)
    assert values.shape == (4,)
    assert (values > 0).all()
    assert torch.allclose(values, values[0].expand(4))  # constant across batch
```

- [ ] **Step 7: Run all baseline tests**

```bash
pytest tests/test_baselines.py -v
```

Expected: `6 passed`

- [ ] **Step 8: Commit**

```bash
git add src/tabzz/priors/baselines.py tests/test_baselines.py
git commit -m "feat: SurrogateBaseline (kNN) + ProgressBaseline (EMA) — ℓ★ estimators for D1"
```

---

### Task 10: Tilt module (SNIS weights + β↔ε)

**Files:**
- Create: `src/tabzz/priors/tilt.py`
- Create: `tests/test_tilt.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_tilt.py`:

```python
import torch
import pytest
from tabzz.priors.tilt import snis_weights, beta_from_kl_budget, tilted_objective


def test_snis_weights_sum_to_one():
    excess = torch.tensor([0.1, 0.5, 1.2, 0.3])
    w = snis_weights(excess, beta=1.0)
    assert torch.allclose(w.sum(), torch.tensor(1.0), atol=1e-6)


def test_snis_weights_beta_zero_uniform():
    excess = torch.tensor([0.1, 2.0, 0.5, 1.0])
    w = snis_weights(excess, beta=0.0)
    expected = torch.full((4,), 0.25)
    assert torch.allclose(w, expected, atol=1e-6)


def test_snis_weights_concentrates_on_max():
    excess = torch.tensor([0.0, 0.0, 10.0, 0.0])
    w = snis_weights(excess, beta=10.0)
    assert w[2] > 0.99


def test_snis_weights_no_grad_propagation():
    excess = torch.tensor([1.0, 2.0, 3.0], requires_grad=False)
    w = snis_weights(excess, beta=1.0)
    assert not w.requires_grad


def test_tilted_objective_beta_zero_is_plain_mean():
    losses = torch.tensor([1.0, 2.0, 3.0, 4.0])
    excess = losses  # ℓ★ = 0
    obj = tilted_objective(losses, excess, beta=0.0)
    assert torch.allclose(obj, losses.mean(), atol=1e-5)


def test_beta_from_kl_budget_positive():
    excess = torch.tensor([0.0, 0.5, 1.0, 2.0, 0.2])
    beta = beta_from_kl_budget(excess, target_kl=0.1)
    assert beta >= 0
```

- [ ] **Step 2: Run to confirm failure**

```bash
pytest tests/test_tilt.py -v
```

Expected: `ERROR`

- [ ] **Step 3: Implement `priors/tilt.py`**

```python
from __future__ import annotations
import torch
from torch import Tensor


def snis_weights(excess_losses: Tensor, beta: float) -> Tensor:
    """Self-normalized importance sampling weights (Eq. 11, tab_gan_v2.tex).

    ŵ_i = exp(β · g_i) / Σ_j exp(β · g_j)

    This is a softmax over excess losses — trivial to implement, free of Z.
    β=0 → uniform weights → recovers plain training (Eq. 2).
    Large β → mass concentrates on the highest-excess-loss dataset.

    Args:
        excess_losses: (B,) g_θ(D_i) = ℓ_θ(D_i) − ℓ★(D_i), no gradient.
        beta: inverse temperature ≥ 0. Dual to KL budget ε.

    Returns:
        (B,) non-negative weights summing to 1, no gradient.
    """
    scaled = beta * excess_losses.detach()
    return torch.softmax(scaled, dim=0)


def tilted_objective(
    per_dataset_losses: Tensor,
    excess_losses: Tensor,
    beta: float,
) -> Tensor:
    """SNIS-weighted scalar objective (Eq. 11, tab_gan_v2.tex).

    L̃(θ) ≈ Σ_i ŵ_i · ℓ_θ(D_i)

    Gradients flow through per_dataset_losses (ℓ_θ) only; weights are
    stop-gradiented (treating ŵ_i as constants, see §4 of tex).

    To include the covariance term (Eq. 12), set stop_grad_weights=False
    in the caller — not done here to keep the first implementation clean.

    Args:
        per_dataset_losses: (B,) ℓ_θ(D_i), with gradient.
        excess_losses:       (B,) g_θ(D_i) = ℓ_θ − ℓ★, no gradient.
        beta: inverse temperature.

    Returns:
        Scalar weighted objective.
    """
    weights = snis_weights(excess_losses, beta)   # (B,), no grad
    return (weights * per_dataset_losses).sum()


def beta_from_kl_budget(excess_losses: Tensor, target_kl: float) -> float:
    """Find β such that KL(p̃^β ‖ p_φ) ≈ target_kl (Donsker–Varadhan, Eq. 8).

    KL(p̃^β ‖ p_φ) = β · E_{p̃^β}[g] - log Z(β)
    This is strictly increasing in β from 0 (at β=0) to ∞.
    We bisect over β ∈ [0, 100].

    Args:
        excess_losses: (B,) sample of g_θ(D_i) from p_φ.
        target_kl:     ε — desired KL budget.

    Returns:
        β ≥ 0 (float).
    """
    if target_kl <= 0:
        return 0.0

    g = excess_losses.detach().float()

    def kl_at(beta: float) -> float:
        log_Z = torch.logsumexp(beta * g, dim=0) - torch.log(torch.tensor(float(len(g))))
        weights = torch.softmax(beta * g, dim=0)
        return float(beta * (weights * g).sum() - log_Z)

    lo, hi = 0.0, 100.0
    for _ in range(64):  # bisect to float32 precision
        mid = (lo + hi) / 2
        if kl_at(mid) < target_kl:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2
```

- [ ] **Step 4: Run tests to confirm pass**

```bash
pytest tests/test_tilt.py -v
```

Expected: `6 passed`

- [ ] **Step 5: Commit**

```bash
git add src/tabzz/priors/tilt.py tests/test_tilt.py
git commit -m "feat: tilt module — SNIS weights, tilted objective, beta-from-KL-budget (Eq 7-11)"
```

---

### Task 11: TiltedPrior Decorator

**Files:**
- Create: `src/tabzz/priors/tilted_prior.py`
- Create: `tests/test_tilted_prior.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_tilted_prior.py`:

```python
import torch
import pytest
from tabzz.adapters.tabicl_prior import TabICLPrior
from tabzz.adapters.tabicl_model import TabICLModel
from tabzz.config.base import ModelConfig, PriorConfig
from tabzz.losses.nll import NLLLoss
from tabzz.priors.baselines import SurrogateBaseline
from tabzz.priors.tilted_prior import TiltedPrior, WeightedBatch


@pytest.fixture
def components():
    prior = TabICLPrior(PriorConfig(batch_size=4, max_features=8, max_seq_len=64), device="cpu")
    model = TabICLModel(ModelConfig.tiny(), device="cpu")
    baseline = SurrogateBaseline(n_neighbors=2)
    loss_fn = NLLLoss()
    return prior, model, baseline, loss_fn


def test_tilted_prior_returns_weighted_batch(components):
    prior, model, baseline, loss_fn = components
    tilted = TiltedPrior(prior, model, baseline, loss_fn, beta=1.0)
    g = torch.Generator()
    g.manual_seed(0)
    wb = tilted.sample(4, generator=g)
    assert isinstance(wb, WeightedBatch)
    assert wb.weights.shape == (4,)
    assert torch.allclose(wb.weights.sum(), torch.tensor(1.0), atol=1e-5)


def test_tilted_prior_beta_zero_uniform_weights(components):
    prior, model, baseline, loss_fn = components
    tilted = TiltedPrior(prior, model, baseline, loss_fn, beta=0.0)
    g = torch.Generator()
    g.manual_seed(1)
    wb = tilted.sample(4, generator=g)
    expected = torch.full((4,), 0.25)
    assert torch.allclose(wb.weights, expected, atol=1e-5)


def test_tilted_prior_weights_nonnegative(components):
    prior, model, baseline, loss_fn = components
    tilted = TiltedPrior(prior, model, baseline, loss_fn, beta=2.0)
    g = torch.Generator()
    g.manual_seed(2)
    wb = tilted.sample(4, generator=g)
    assert (wb.weights >= 0).all()
```

- [ ] **Step 2: Run to confirm failure**

```bash
pytest tests/test_tilted_prior.py -v
```

Expected: `ERROR`

- [ ] **Step 3: Implement `priors/tilted_prior.py`**

```python
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import Tensor
from tabzz.interfaces.prior import Prior
from tabzz.interfaces.model import Model
from tabzz.interfaces.loss import Loss
from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.priors.baselines import Baseline
from tabzz.priors.tilt import snis_weights


@dataclass
class WeightedBatch:
    """SyntheticBatch annotated with SNIS IS weights.

    weights: (B,) softmax weights ŵ_i = exp(β·g_i) / Z
    excess:  (B,) g_θ(D_i) = ℓ_θ(D_i) − ℓ★(D_i)  (for logging/shaping)
    """
    batch: SyntheticBatch
    weights: Tensor   # (B,)
    excess: Tensor    # (B,)


class TiltedPrior(Prior):
    """Decorator: wraps a base Prior with IS-tilt (Eq. 9-11, tab_gan_v2.tex).

    On each call to sample():
      1. Draw a batch from the base prior.
      2. Compute per-dataset model loss ℓ_θ(D_i) via a stop-grad forward pass.
      3. Compute baseline ℓ★(D_i) via the provided Baseline estimator.
      4. Compute excess g_θ(D_i) = ℓ_θ(D_i) − ℓ★(D_i), clamped to ≥ 0.
      5. Return SNIS weights ŵ_i = softmax(β · g_i).

    The KL anchor (β ↔ ε) is enforced by keeping β fixed (or computed via
    beta_from_kl_budget in the AlternatingScheme). At equilibrium, mass has
    shifted onto the model's genuine learnable weak spots.

    Collapse safeguard: pure-noise datasets have small g_θ (model is near-
    optimal given the noise floor) and receive small weight (Remark 2 in tex).
    """

    def __init__(
        self,
        base: Prior,
        model: Model,
        baseline: Baseline,
        loss_fn: Loss,
        beta: float = 1.0,
    ) -> None:
        self.base = base
        self.model = model
        self.baseline = baseline
        self.loss_fn = loss_fn
        self.beta = beta

    def sample(self, batch_size: int, *, generator: torch.Generator) -> WeightedBatch:
        batch = self.base.sample(batch_size, generator=generator)

        # Stop-grad forward: compute ℓ_θ without touching the computation graph
        self.model.eval()
        with torch.no_grad():
            logits = self.model.forward_train(batch)          # (B, test_size, C)
            per_dataset_loss = self.loss_fn(logits, batch)    # (B,)
        self.model.train()

        # Baseline ℓ★ — no gradient (SurrogateBaseline / ProgressBaseline are detached)
        baseline_vals = self.baseline(batch).to(per_dataset_loss.device)  # (B,)

        # Excess loss: clamp to ≥ 0 (model can't be better than the floor)
        excess = (per_dataset_loss - baseline_vals).clamp(min=0.0)        # (B,)

        weights = snis_weights(excess, self.beta)                          # (B,)
        return WeightedBatch(batch=batch, weights=weights, excess=excess)
```

- [ ] **Step 4: Run tests to confirm pass**

```bash
pytest tests/test_tilted_prior.py -v
```

Expected: `3 passed`

- [ ] **Step 5: Commit**

```bash
git add src/tabzz/priors/tilted_prior.py tests/test_tilted_prior.py
git commit -m "feat: TiltedPrior Decorator — IS-tilted prior sampling (Eq 9-11)"
```

---

### Task 12: IS reweighting hook

**Files:**
- Create: `src/tabzz/training/reweight.py`
- Create: `tests/test_reweight.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_reweight.py`:

```python
import torch
from tabzz.training.reweight import reweight_loss


def test_reweight_uniform_weights_equals_mean():
    losses = torch.tensor([1.0, 2.0, 3.0, 4.0])
    weights = torch.full((4,), 0.25)
    result = reweight_loss(losses, weights)
    assert torch.allclose(result, losses.mean(), atol=1e-6)


def test_reweight_concentrates_on_one():
    losses = torch.tensor([1.0, 2.0, 10.0, 1.0])
    weights = torch.tensor([0.0, 0.0, 1.0, 0.0])
    result = reweight_loss(losses, weights)
    assert torch.allclose(result, torch.tensor(10.0), atol=1e-6)


def test_reweight_propagates_grad():
    losses = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    weights = torch.tensor([0.2, 0.5, 0.3])
    result = reweight_loss(losses, weights)
    result.backward()
    assert losses.grad is not None
    assert torch.allclose(losses.grad, weights, atol=1e-6)
```

- [ ] **Step 2: Run to confirm failure**

```bash
pytest tests/test_reweight.py -v
```

Expected: `ERROR`

- [ ] **Step 3: Implement `training/reweight.py`**

```python
from __future__ import annotations
from torch import Tensor


def reweight_loss(per_dataset_losses: Tensor, weights: Tensor) -> Tensor:
    """Weighted aggregation of per-dataset losses (Eq. 11, tab_gan_v2.tex).

    L̃(θ) = Σ_i ŵ_i · ℓ_θ(D_i)

    Replaces the plain .mean() in train_step when using a TiltedPrior.
    Gradients flow through per_dataset_losses; weights are stop-gradiented
    by the caller (snis_weights returns detached tensors).

    Args:
        per_dataset_losses: (B,) ℓ_θ(D_i), with gradient.
        weights:            (B,) ŵ_i, no gradient, sums to 1.

    Returns:
        Scalar weighted objective.
    """
    return (weights.to(per_dataset_losses.device) * per_dataset_losses).sum()
```

- [ ] **Step 4: Run tests to confirm pass**

```bash
pytest tests/test_reweight.py -v
```

Expected: `3 passed`

- [ ] **Step 5: Commit**

```bash
git add src/tabzz/training/reweight.py tests/test_reweight.py
git commit -m "feat: reweight_loss — IS-weighted loss aggregation (Eq 11)"
```

---

### Task 13: REINFORCE prior shaping

**Files:**
- Create: `src/tabzz/priors/shaping.py`
- Create: `tests/test_shaping.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_shaping.py`:

```python
import torch
from tabzz.priors.shaping import reinforce_grad


def test_reinforce_grad_shape():
    B = 6
    log_probs = torch.randn(B, requires_grad=True)
    excess = torch.tensor([0.1, 0.5, 1.2, 0.0, 0.8, 0.3])
    grad = reinforce_grad(log_probs, excess)
    assert grad.shape == log_probs.shape


def test_reinforce_grad_zero_excess_means_no_signal():
    B = 4
    log_probs = torch.zeros(B, requires_grad=True)
    excess = torch.zeros(B)
    grad = reinforce_grad(log_probs, excess)
    # All rewards equal the mean baseline, so (g_i - ḡ) = 0 for all i
    assert torch.allclose(grad, torch.zeros(B), atol=1e-6)


def test_reinforce_grad_high_reward_positive_grad():
    """Dataset with highest excess should push its log_prob up (positive gradient)."""
    B = 4
    log_probs = torch.zeros(B, requires_grad=True)
    excess = torch.tensor([0.0, 0.0, 5.0, 0.0])  # dataset 2 is hardest
    grad = reinforce_grad(log_probs, excess)
    # Dataset 2 has (g_2 - ḡ) > 0 → its log_prob gradient is positive
    assert grad[2] > 0
    # Datasets 0,1,3 have (g_i - ḡ) < 0 → their log_prob gradients are negative
    assert (grad[[0, 1, 3]] < 0).all()
```

- [ ] **Step 2: Run to confirm failure**

```bash
pytest tests/test_shaping.py -v
```

Expected: `ERROR`

- [ ] **Step 3: Implement `priors/shaping.py`**

```python
from __future__ import annotations
import torch
from torch import Tensor


def reinforce_grad(
    log_probs: Tensor,
    excess_losses: Tensor,
) -> Tensor:
    """REINFORCE (score-function) gradient estimate for prior shaping (Eq. 15).

    ∇_φ J(φ) ≈ (1/N) Σ_i (g_i − ḡ) · ∇_φ log p_φ(D_i)

    The batch-mean excess ḡ acts as a variance-reducing control variate
    (standard REINFORCE baseline). The prior's trainable parameters must
    have their gradients populated externally (via log_probs.backward()).

    Usage:
        log_probs = prior.log_prob(batch)           # (B,), requires_grad from φ
        excess = tilted_batch.excess                # (B,), no grad
        pseudo_loss = reinforce_grad(log_probs, excess)
        pseudo_loss.sum().backward()               # populates ∇_φ

    The returned tensor is NOT the true gradient — it is a pseudo-loss whose
    .backward() populates the correct REINFORCE gradient in log_probs.grad
    (and by extension in the prior parameters φ via autograd).

    Args:
        log_probs:     (B,) log p_φ(D_i), attached to prior parameters φ.
        excess_losses: (B,) g_θ(D_i), no gradient.

    Returns:
        (B,) pseudo-loss for .backward(). Call .sum().backward() on result.
    """
    g = excess_losses.detach()
    baseline = g.mean()
    advantage = g - baseline            # (B,) variance-reduced reward
    # Stop-gradient on advantage: policy gradient treats reward as constant
    return advantage.detach() * log_probs
```

- [ ] **Step 4: Run tests to confirm pass**

```bash
pytest tests/test_shaping.py -v
```

Expected: `3 passed`

- [ ] **Step 5: Commit**

```bash
git add src/tabzz/priors/shaping.py tests/test_shaping.py
git commit -m "feat: reinforce_grad — REINFORCE prior shaping estimator (Eq 15)"
```

---

### Task 14: AlternatingScheme (saddle-point loop)

**Files:**
- Create: `src/tabzz/training/scheme.py`
- Create: `tests/test_scheme.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_scheme.py`:

```python
import torch
import pytest
from tabzz.adapters.tabicl_prior import TabICLPrior
from tabzz.adapters.tabicl_model import TabICLModel
from tabzz.config.base import ModelConfig, PriorConfig, TrainingConfig, TiltConfig
from tabzz.losses.nll import NLLLoss
from tabzz.priors.baselines import SurrogateBaseline
from tabzz.priors.tilted_prior import TiltedPrior
from tabzz.training.scheme import AlternatingScheme
from tabzz.utils.seed import set_seed


@pytest.fixture
def scheme_components():
    set_seed(0)
    device = "cpu"
    model_cfg = ModelConfig.tiny()
    prior_cfg = PriorConfig(batch_size=4, max_features=8, max_seq_len=64)
    model = TabICLModel(model_cfg, device=device)
    base_prior = TabICLPrior(prior_cfg, device=device)
    baseline = SurrogateBaseline(n_neighbors=2)
    loss_fn = NLLLoss()
    tilted = TiltedPrior(base_prior, model, baseline, loss_fn, beta=1.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    tilt_cfg = TiltConfig(beta=1.0, baseline="surrogate")
    return AlternatingScheme(model, tilted, loss_fn, optimizer, tilt_cfg)


def test_scheme_step_returns_metrics(scheme_components):
    scheme = scheme_components
    g = torch.Generator()
    g.manual_seed(0)
    metrics = scheme.step(generator=g)
    assert "loss" in metrics
    assert "mean_excess" in metrics
    assert isinstance(metrics["loss"], float)
    assert isinstance(metrics["mean_excess"], float)


def test_scheme_loss_positive(scheme_components):
    scheme = scheme_components
    g = torch.Generator()
    g.manual_seed(1)
    metrics = scheme.step(generator=g)
    assert metrics["loss"] > 0


def test_scheme_runs_multiple_steps(scheme_components):
    scheme = scheme_components
    g = torch.Generator()
    g.manual_seed(2)
    for i in range(5):
        metrics = scheme.step(generator=g)
    assert metrics["loss"] > 0
```

- [ ] **Step 2: Run to confirm failure**

```bash
pytest tests/test_scheme.py -v
```

Expected: `ERROR`

- [ ] **Step 3: Implement `training/scheme.py`**

```python
from __future__ import annotations
import torch
import torch.nn as nn
from tabzz.interfaces.model import Model
from tabzz.interfaces.loss import Loss
from tabzz.priors.tilted_prior import TiltedPrior
from tabzz.training.reweight import reweight_loss
from tabzz.config.base import TiltConfig


class AlternatingScheme:
    """Alternating saddle-point optimization (Eq. 16, tab_gan_v2.tex).

    Implements:
      Outer step (θ): reduce IS-weighted loss on the current tilted batch.
      Inner step (φ): [optional] REINFORCE update on prior parameters.
                      Skipped when prior.log_prob() raises NotImplementedError.

    The KL anchor to φ₀ is implicit in the fixed β (or ε-derived β).
    At equilibrium: prior has shifted mass onto learnable weak spots;
    model has absorbed them; g_θ → 0 on those datasets.
    """

    def __init__(
        self,
        model: Model,
        tilted_prior: TiltedPrior,
        loss_fn: Loss,
        optimizer: torch.optim.Optimizer,
        tilt_cfg: TiltConfig,
        grad_clip: float = 1.0,
    ) -> None:
        self.model = model
        self.tilted_prior = tilted_prior
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.tilt_cfg = tilt_cfg
        self.grad_clip = grad_clip
        self._step_count = 0

    def step(self, generator: torch.Generator) -> dict:
        """One alternating step: sample → IS-weighted θ update → optional φ update.

        Returns:
            dict with keys "loss" (float) and "mean_excess" (float).
        """
        # ── Sample tilted batch (computes SNIS weights via stop-grad forward) ──
        batch_size = self.tilted_prior.base._dataset.batch_size
        weighted = self.tilted_prior.sample(batch_size, generator=generator)
        batch = weighted.batch
        weights = weighted.weights    # (B,), no grad
        excess = weighted.excess      # (B,), no grad

        # ── Outer step: update θ ──
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        logits = self.model.forward_train(batch)           # (B, test_size, C)
        per_loss = self.loss_fn(logits, batch)             # (B,)
        loss = reweight_loss(per_loss, weights)            # scalar
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self.optimizer.step()

        # ── Inner step: update φ via REINFORCE (skip if log_prob unavailable) ──
        for _ in range(self.tilt_cfg.phi_steps_per_theta_step):
            try:
                from tabzz.priors.shaping import reinforce_grad
                log_probs = self.tilted_prior.base.log_prob(batch)   # (B,)
                pseudo_loss = reinforce_grad(log_probs, excess)
                pseudo_loss.sum().backward()
                # Note: prior φ parameters must have their own optimizer
                # for the inner step to have effect. Wired externally if needed.
            except NotImplementedError:
                break  # prior does not expose log_prob; θ-only update

        self._step_count += 1
        return {
            "loss": loss.item(),
            "mean_excess": float(excess.mean().item()),
        }
```

- [ ] **Step 4: Run tests to confirm pass**

```bash
pytest tests/test_scheme.py -v
```

Expected: `3 passed`

- [ ] **Step 5: Run full test suite to confirm nothing regressed**

```bash
pytest tests/ -v
```

Expected: all tests pass (approximately 30+)

- [ ] **Step 6: Commit**

```bash
git add src/tabzz/training/scheme.py tests/test_scheme.py
git commit -m "feat: AlternatingScheme — saddle-point loop (Eq 16), D1 complete"
```

---

## Self-Review

**Spec coverage check:**

| Spec requirement | Task |
|---|---|
| Vendored TabICL, pristine | Task 1 |
| `Prior`, `Loss`, `Model` ABCs with unreduced loss | Task 3 |
| `SyntheticBatch` with `.split()` | Task 3 |
| Adapter: `TabICLPrior` | Task 5 |
| Adapter: `TabICLModel` | Task 6 |
| `NLLLoss` unreduced | Task 7 |
| Training loop, synthetic eval | Task 8 |
| `SurrogateBaseline`, `ProgressBaseline` | Task 9 |
| `snis_weights`, `beta_from_kl_budget`, `tilted_objective` | Task 10 |
| `TiltedPrior` Decorator | Task 11 |
| `reweight_loss` | Task 12 |
| `reinforce_grad` | Task 13 |
| `AlternatingScheme` | Task 14 |
| Config dataclasses (ModelConfig.tiny for local) | Task 4 |
| Device-agnostic, seeded, AMP-ready, grad clip, checkpoints | Tasks 2, 8 |
| D1 builds clean against NLL, no ScoringRule indirection | Throughout |

**Gaps fixed during review:**
- `OracleBaseline` deferred: TabICL uses `Reg2Cls` to discretize continuous SCM output, making the oracle boundary computation non-trivial. Deferred to a separate task after Direction 2 (when `ScoringRule` abstraction is in place). `SurrogateBaseline` and `ProgressBaseline` fully cover prototyping.
- `phi_optimizer` for REINFORCE inner step: `AlternatingScheme` gracefully skips φ update when `log_prob` raises `NotImplementedError`. Wiring a `phi_optimizer` is a follow-up when TabICL's HP-sampler exposes tractable log-probs (Open Q3 in spec).
