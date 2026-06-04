# Learnable HP Prior Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the fixed `TabICLPrior` with `LearnableHPPrior` whose meta-distribution parameters φ are updated via REINFORCE, with `DifferentiableMLPSCM` built-but-frozen for Phase B reparameterisation.

**Architecture:** `LearnableHPPrior(nn.Module, Prior)` holds φ as `nn.ParameterDict`; `sample()` draws HP values from `torch.distributions`, calls an adapter (`scm_factory.py`) to generate datasets via MLPSCM, and caches per-dataset `log_probs` for the REINFORCE step. Rail guards (`hp_guards.py`) add KL + entropy penalties to the phi step loss. `AlternatingScheme` gets `phi_optimizer` and `guard_cfg` args to activate the wired-but-dormant phi step.

**Tech Stack:** PyTorch `nn.Module`, `torch.distributions`, `tabicl.prior._mlp_scm.MLPSCM`, `tabicl.prior._reg2cls.Reg2Cls`, `tabicl.prior._dataset.SCMPrior` (for `delete_unique_features` / `sanity_check` static methods).

---

## File structure

| File | Action | Responsibility |
|---|---|---|
| `src/tabzz/config/base.py` | Modify | Add `LearnableHPConfig` dataclass |
| `src/tabzz/adapters/scm_factory.py` | Create | Only file allowed to import MLPSCM/Reg2Cls; generates one (X,y,d) triple |
| `src/tabzz/priors/hp_guards.py` | Create | `kl_from_init`, `entropy_floor`, `clamp_phi`, `CLAMP_BOUNDS` |
| `src/tabzz/priors/learnable_hp_prior.py` | Create | `HPSample`, `LearnableHPPrior` — φ params, sampling, log_prob |
| `src/tabzz/priors/differentiable_scm.py` | Create | `DifferentiableGaussianNoise`, `DifferentiableMLPSCM` — Phase B frozen |
| `src/tabzz/training/scheme.py` | Modify | Add `phi_optimizer`, `guard_cfg`; wire phi step; add monitoring keys |
| `tests/test_hp_guards.py` | Create | Unit tests for all three guard functions |
| `tests/test_learnable_hp_prior.py` | Create | Unit tests for φ construction, sampling, log_prob, scheme integration |

---

### Task 1: `LearnableHPConfig` in `config/base.py`

**Files:**
- Modify: `src/tabzz/config/base.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_learnable_hp_prior.py
from tabzz.config.base import LearnableHPConfig

def test_learnable_hp_config_defaults():
    cfg = LearnableHPConfig()
    assert cfg.phi_lr == 1e-3
    assert cfg.kl_weight == 0.1
    assert cfg.entropy_weight == 0.1
    assert cfg.min_entropy == 0.3
    assert cfg.reparam is False
```

- [ ] **Step 2: Run to verify it fails**

```
conda run -n tabzz python -m pytest tests/test_learnable_hp_prior.py::test_learnable_hp_config_defaults -v
```

Expected: `ImportError` or `AttributeError` — `LearnableHPConfig` does not exist yet.

- [ ] **Step 3: Add `LearnableHPConfig` to `src/tabzz/config/base.py`**

Append after the existing `TiltConfig` dataclass:

```python
@dataclass
class LearnableHPConfig:
    """Learnable HP prior hyperparameters."""

    phi_lr: float = 1e-3
    kl_weight: float = 0.1
    entropy_weight: float = 0.1
    min_entropy: float = 0.3       # nats; entropy floor for discrete HP distributions
    reparam: bool = False          # Phase B gate — set True to activate DifferentiableMLPSCM
```

- [ ] **Step 4: Run to verify it passes**

```
conda run -n tabzz python -m pytest tests/test_learnable_hp_prior.py::test_learnable_hp_config_defaults -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```
git add src/tabzz/config/base.py tests/test_learnable_hp_prior.py
git commit -m "feat: LearnableHPConfig dataclass"
```

---

### Task 2: `hp_guards.py` — KL penalty, entropy floor, hard clamps

**Files:**
- Create: `src/tabzz/priors/hp_guards.py`
- Create: `tests/test_hp_guards.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_hp_guards.py
import math
import torch
import torch.nn as nn
import pytest
from tabzz.priors.hp_guards import kl_from_init, entropy_floor, clamp_phi, CLAMP_BOUNDS


def _make_phi():
    """Minimal phi with one continuous and one discrete HP."""
    return nn.ParameterDict({
        "init_std_log_mean": nn.Parameter(torch.tensor(0.0)),
        "init_std_log_std":  nn.Parameter(torch.tensor(-1.0)),
        "is_causal_logits":  nn.Parameter(torch.zeros(2)),
    })


def test_kl_from_init_zero_at_init():
    phi = _make_phi()
    phi_0 = {k: v.detach().clone() for k, v in phi.items()}
    kl = kl_from_init(phi, phi_0)
    assert kl.item() == pytest.approx(0.0, abs=1e-5)


def test_kl_from_init_positive_after_perturbation():
    phi = _make_phi()
    phi_0 = {k: v.detach().clone() for k, v in phi.items()}
    with torch.no_grad():
        phi["init_std_log_mean"].fill_(2.0)
    kl = kl_from_init(phi, phi_0)
    assert kl.item() > 0.0


def test_kl_has_grad():
    phi = _make_phi()
    phi_0 = {k: v.detach().clone() for k, v in phi.items()}
    kl = kl_from_init(phi, phi_0)
    kl.backward()
    assert phi["init_std_log_mean"].grad is not None


def test_entropy_floor_zero_when_above_threshold():
    phi = nn.ParameterDict({"x_logits": nn.Parameter(torch.zeros(4))})  # uniform → H=log(4)≈1.39
    penalty = entropy_floor(phi, min_entropy=0.3)
    assert penalty.item() == pytest.approx(0.0, abs=1e-5)


def test_entropy_floor_positive_when_collapsed():
    phi = nn.ParameterDict({"x_logits": nn.Parameter(torch.tensor([100.0, -100.0]))})
    penalty = entropy_floor(phi, min_entropy=0.3)
    assert penalty.item() > 0.0


def test_clamp_phi_keeps_within_bounds():
    phi = nn.ParameterDict({
        "init_std_log_mean": nn.Parameter(torch.tensor(100.0)),  # way above max
        "noise_std_log_mean": nn.Parameter(torch.tensor(-100.0)),  # way below min
    })
    clamp_phi(phi)
    lo, hi = CLAMP_BOUNDS["init_std_log_mean"]
    assert phi["init_std_log_mean"].item() <= hi + 1e-6
    lo2, hi2 = CLAMP_BOUNDS["noise_std_log_mean"]
    assert phi["noise_std_log_mean"].item() >= lo2 - 1e-6
```

- [ ] **Step 2: Run to verify they fail**

```
conda run -n tabzz python -m pytest tests/test_hp_guards.py -v
```

Expected: `ImportError` — module does not exist yet.

- [ ] **Step 3: Create `src/tabzz/priors/hp_guards.py`**

```python
import math

import torch
import torch.nn as nn
from torch import Tensor


CLAMP_BOUNDS: dict[str, tuple[float, float]] = {
    "init_std_log_mean":    (math.log(0.01),    math.log(10.0)),
    "noise_std_log_mean":   (math.log(0.0001),  math.log(0.3)),
    "num_layers_log_mean":  (math.log(2.0),     math.log(12.0)),
    "num_causes_log_mean":  (math.log(1.0),     math.log(20.0)),
    "hidden_dim_log_mean":  (math.log(4.0),     math.log(256.0)),
    "init_std_log_std":     (-4.0, 2.0),
    "noise_std_log_std":    (-4.0, 2.0),
    "num_layers_log_std":   (-4.0, 2.0),
    "num_causes_log_std":   (-4.0, 2.0),
    "hidden_dim_log_std":   (-4.0, 2.0),
    "mlp_dropout_prob_log_b": (-2.0, 4.0),
    "mlp_dropout_prob_log_k": (-2.0, 4.0),
}


def kl_from_init(phi: nn.ParameterDict, phi_0: dict[str, Tensor]) -> Tensor:
    """KL(current phi distributions || initial phi_0 distributions), summed over all HPs.

    Args:
        phi: Current learnable HP meta-distribution parameters.
        phi_0: Frozen snapshot of phi at initialisation time.

    Returns:
        Scalar KL penalty with grad w.r.t. phi.
    """
    total = torch.zeros(1, device=next(iter(phi.values())).device)
    processed: set[str] = set()

    # Continuous: Normal in log-space (log_mean / log_std pairs)
    for key in phi:
        if key.endswith("_log_mean") and key not in processed:
            hp_name = key[: -len("_log_mean")]
            std_key = f"{hp_name}_log_std"
            if std_key not in phi:
                continue
            mu = phi[key]
            log_s = phi[std_key]
            mu_0 = phi_0[key]
            log_s_0 = phi_0[std_key]
            s = log_s.exp()
            s_0 = log_s_0.exp()
            kl = log_s_0 - log_s + (s**2 + (mu - mu_0) ** 2) / (2 * s_0**2) - 0.5
            total = total + kl
            processed |= {key, std_key}

    # Beta: log_b / log_k pairs
    for key in phi:
        if key.endswith("_log_b") and key not in processed:
            hp_name = key[: -len("_log_b")]
            k_key = f"{hp_name}_log_k"
            if k_key not in phi:
                continue
            b = phi[key].exp()
            k = phi[k_key].exp()
            b_0 = phi_0[key].exp()
            k_0 = phi_0[k_key].exp()
            kl = (
                torch.lgamma(b_0 + k_0) - torch.lgamma(b_0) - torch.lgamma(k_0)
                - torch.lgamma(b + k) + torch.lgamma(b) + torch.lgamma(k)
                + (b - b_0) * torch.digamma(b)
                + (k - k_0) * torch.digamma(k)
                + (b_0 + k_0 - b - k) * torch.digamma(b + k)
            )
            total = total + kl
            processed |= {key, k_key}

    # Discrete: Categorical logits
    for key in phi:
        if key.endswith("_logits") and key not in processed:
            logits = phi[key]
            logits_0 = phi_0[key]
            p = logits.softmax(dim=-1)
            p_0 = logits_0.softmax(dim=-1)
            kl = (p * (p.log() - p_0.log().detach())).sum()
            total = total + kl
            processed.add(key)

    return total.squeeze()


def entropy_floor(phi: nn.ParameterDict, min_entropy: float) -> Tensor:
    """Penalty for discrete HP distributions whose entropy falls below min_entropy.

    Args:
        phi: Current learnable HP meta-distribution parameters.
        min_entropy: Minimum entropy in nats (e.g. 0.3).

    Returns:
        Scalar penalty >= 0, with grad w.r.t. phi.
    """
    total = torch.zeros(1, device=next(iter(phi.values())).device)
    for key in phi:
        if key.endswith("_logits"):
            p = phi[key].softmax(dim=-1)
            H = -(p * p.log().clamp(min=-20.0)).sum()
            total = total + torch.relu(torch.tensor(min_entropy, device=p.device) - H)
    return total.squeeze()


def clamp_phi(
    phi: nn.ParameterDict,
    bounds: dict[str, tuple[float, float]] = CLAMP_BOUNDS,
) -> None:
    """Hard-clamp phi parameters in-place to keep sampled HP values in valid ranges.

    Args:
        phi: Current learnable HP meta-distribution parameters (modified in-place).
        bounds: Dict mapping parameter key to (lo, hi) clamp range. Defaults to CLAMP_BOUNDS.
    """
    for key, (lo, hi) in bounds.items():
        if key in phi:
            phi[key].data.clamp_(lo, hi)
```

- [ ] **Step 4: Run to verify all pass**

```
conda run -n tabzz python -m pytest tests/test_hp_guards.py -v
```

Expected: 6/6 PASS.

- [ ] **Step 5: Commit**

```
git add src/tabzz/priors/hp_guards.py tests/test_hp_guards.py
git commit -m "feat: hp_guards — kl_from_init, entropy_floor, clamp_phi"
```

---

### Task 3: `adapters/scm_factory.py` — MLPSCM dataset generation

**Files:**
- Create: `src/tabzz/adapters/scm_factory.py`

This is the only file outside `adapters/` that may import from `tabicl.prior`. It wraps the MLPSCM → Reg2Cls → sanitise pipeline into a single function returning `(X, y, d)` tensors.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_learnable_hp_prior.py  (append)
import torch
import torch.nn as nn
from tabzz.adapters.scm_factory import generate_scm_dataset


def test_generate_scm_dataset_shapes():
    hp_dict = {
        "is_causal": True,
        "num_causes": 5,
        "y_is_effect": True,
        "in_clique": False,
        "sort_features": True,
        "num_layers": 3,
        "hidden_dim": 20,
        "mlp_activations": nn.Tanh,
        "init_std": 1.0,
        "block_wise_dropout": True,
        "mlp_dropout_prob": 0.1,
        "sampling": "normal",
        "pre_sample_cause_stats": False,
        "noise_std": 0.01,
        "pre_sample_noise_std": False,
        "multiclass_type": "value",
    }
    X, y, d = generate_scm_dataset(
        hp_dict=hp_dict,
        seq_len=32,
        num_features=5,
        train_size=20,
        max_features=10,
        max_classes=5,
        device="cpu",
    )
    assert X.shape == (32, 10), f"Expected (32, 10), got {X.shape}"
    assert y.shape == (32,)
    assert d.shape == ()
    assert d.item() > 0
```

- [ ] **Step 2: Run to verify it fails**

```
conda run -n tabzz python -m pytest tests/test_learnable_hp_prior.py::test_generate_scm_dataset_shapes -v
```

Expected: `ImportError`.

- [ ] **Step 3: Create `src/tabzz/adapters/scm_factory.py`**

```python
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

# vendored TabICL imports — only adapters/ may import from third_party
from tabicl.prior._mlp_scm import MLPSCM
from tabicl.prior._reg2cls import Reg2Cls
from tabicl.prior._dataset import SCMPrior


def generate_scm_dataset(
    hp_dict: dict,
    seq_len: int,
    num_features: int,
    train_size: int,
    max_features: int,
    max_classes: int,
    device: str,
) -> tuple[Tensor, Tensor, Tensor]:
    """Generate one (X, y, d) dataset triple via MLPSCM + Reg2Cls.

    Args:
        hp_dict: HP values sampled from LearnableHPPrior (Python scalars/objects).
        seq_len: Total sequence length (train + test rows).
        num_features: Number of active features for this dataset.
        train_size: Number of train rows.
        max_features: Padding target for X's last dimension.
        max_classes: Maximum number of target classes.
        device: Torch device string.

    Returns:
        X: (seq_len, max_features) float tensor, zero-padded to max_features.
        y: (seq_len,) long tensor of class labels.
        d: scalar long tensor — number of active (non-constant) features.
    """
    num_classes = np.random.randint(2, max_classes + 1)
    params = {
        "seq_len": seq_len,
        "num_features": num_features,
        "max_features": max_features,
        "num_classes": num_classes,
        "train_size": train_size,
        "device": device,
        "multiclass_type": hp_dict.get("multiclass_type", "value"),
        # Reg2Cls fixed params (from DEFAULT_FIXED_HP)
        "balanced": False,
        "multiclass_ordered_prob": 0.0,
        "cat_prob": 0.2,
        "max_categories": float("inf"),
        "scale_by_max_features": False,
        "permute_features": True,
        "permute_labels": True,
    }

    for _ in range(10):  # retry loop for sanity check
        scm = MLPSCM(
            seq_len=seq_len,
            num_features=num_features,
            is_causal=hp_dict.get("is_causal", True),
            num_causes=hp_dict.get("num_causes", 10),
            y_is_effect=hp_dict.get("y_is_effect", True),
            in_clique=hp_dict.get("in_clique", False),
            sort_features=hp_dict.get("sort_features", True),
            num_layers=hp_dict.get("num_layers", 6),
            hidden_dim=hp_dict.get("hidden_dim", 20),
            mlp_activations=hp_dict.get("mlp_activations", nn.Tanh),
            init_std=float(hp_dict.get("init_std", 1.0)),
            block_wise_dropout=hp_dict.get("block_wise_dropout", True),
            mlp_dropout_prob=float(hp_dict.get("mlp_dropout_prob", 0.1)),
            sampling=hp_dict.get("sampling", "normal"),
            pre_sample_cause_stats=hp_dict.get("pre_sample_cause_stats", False),
            noise_std=float(hp_dict.get("noise_std", 0.01)),
            pre_sample_noise_std=hp_dict.get("pre_sample_noise_std", False),
            device=device,
        )
        X_raw, y_raw = scm()
        X_raw, y_raw = Reg2Cls(params)(X_raw, y_raw)

        X_b = X_raw.unsqueeze(0)   # (1, seq_len, num_features)
        y_b = y_raw.unsqueeze(0)   # (1, seq_len)
        d_b = torch.tensor([num_features], device=device, dtype=torch.long)

        X_b, d_b = SCMPrior.delete_unique_features(X_b, d_b)
        if (d_b > 0).all() and SCMPrior.sanity_check(X_b, y_b, train_size):
            X_out = X_b.squeeze(0)   # (seq_len, num_features_active)
            # Pad to max_features
            pad = max_features - X_out.shape[-1]
            if pad > 0:
                X_out = F.pad(X_out, (0, pad))
            return X_out.float(), y_b.squeeze(0).long(), d_b.squeeze(0)

    # Fallback: return a zero dataset (sanity check failed all retries)
    X_fallback = torch.zeros(seq_len, max_features, device=device)
    y_fallback = torch.zeros(seq_len, dtype=torch.long, device=device)
    d_fallback = torch.tensor(1, dtype=torch.long, device=device)
    return X_fallback, y_fallback, d_fallback
```

- [ ] **Step 4: Run to verify it passes**

```
conda run -n tabzz python -m pytest tests/test_learnable_hp_prior.py::test_generate_scm_dataset_shapes -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```
git add src/tabzz/adapters/scm_factory.py tests/test_learnable_hp_prior.py
git commit -m "feat: scm_factory — generate_scm_dataset adapter"
```

---

### Task 4: `LearnableHPPrior` — `__init__`, `log_prob`, `unfreeze_reparam`

**Files:**
- Create: `src/tabzz/priors/learnable_hp_prior.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_learnable_hp_prior.py  (append)
import pytest
import torch
import torch.nn as nn
from tabzz.config.base import LearnableHPConfig, PriorConfig
from tabzz.priors.learnable_hp_prior import LearnableHPPrior
from tabzz.interfaces.dataset import SyntheticBatch


def _make_prior():
    return LearnableHPPrior(
        cfg=LearnableHPConfig(),
        prior_cfg=PriorConfig(batch_size=4, max_features=10, max_seq_len=32),
        device="cpu",
    )


def test_phi_params_exist_and_have_grad():
    prior = _make_prior()
    params = list(prior.parameters())
    assert len(params) > 0
    for p in params:
        assert p.requires_grad


def test_log_prob_raises_before_sample():
    prior = _make_prior()
    dummy_batch = SyntheticBatch(
        X=torch.zeros(4, 32, 10),
        y=torch.zeros(4, 32, dtype=torch.long),
        d=torch.ones(4, dtype=torch.long),
        seq_lens=torch.full((4,), 32, dtype=torch.long),
        train_sizes=torch.full((4,), 20, dtype=torch.long),
    )
    with pytest.raises(RuntimeError, match="sample()"):
        prior.log_prob(dummy_batch)


def test_phi_0_is_frozen():
    prior = _make_prior()
    for k, v in prior.phi_0.items():
        assert not v.requires_grad


def test_unfreeze_reparam():
    prior = _make_prior()
    assert prior.reparam is False
    prior.unfreeze_reparam()
    assert prior.reparam is True
```

- [ ] **Step 2: Run to verify they fail**

```
conda run -n tabzz python -m pytest tests/test_learnable_hp_prior.py::test_phi_params_exist_and_have_grad tests/test_learnable_hp_prior.py::test_log_prob_raises_before_sample tests/test_learnable_hp_prior.py::test_phi_0_is_frozen tests/test_learnable_hp_prior.py::test_unfreeze_reparam -v
```

Expected: `ImportError`.

- [ ] **Step 3: Create `src/tabzz/priors/learnable_hp_prior.py`** (init + log_prob only; sample() added in Task 5)

```python
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from tabicl.prior._prior_config import DEFAULT_SAMPLED_HP
from tabicl.prior._activations import get_activations

from tabzz.config.base import LearnableHPConfig, PriorConfig
from tabzz.interfaces.prior import Prior
from tabzz.interfaces.dataset import SyntheticBatch


@dataclass
class HPSample:
    """Cached output of one LearnableHPPrior.sample() call."""

    log_probs: Tensor  # (B,) log p_phi(hp_i), requires_grad from phi


class LearnableHPPrior(nn.Module, Prior):
    """Prior whose HP meta-distribution parameters phi are updated via REINFORCE.

    Phase A (reparam=False, default): REINFORCE updates all phi via log_prob.
    Phase B (reparam=True): reparameterisation gradients additionally flow through
        DifferentiableMLPSCM weight init. Activate with unfreeze_reparam().

    Implements Prior ABC: sample() returns SyntheticBatch; log_prob() returns
    cached (B,) log-probs from the preceding sample() call.
    """

    def __init__(
        self,
        cfg: LearnableHPConfig,
        prior_cfg: PriorConfig,
        device: str = "cpu",
        reparam: bool = False,
    ) -> None:
        """Initialise phi parameters from DEFAULT_SAMPLED_HP meta-distributions.

        Args:
            cfg: Learnable HP training hyperparameters (lr, guard weights, etc.).
            prior_cfg: Dataset-level config (seq_len range, feature range, etc.).
            device: Torch device string.
            reparam: If True, use DifferentiableMLPSCM for gradient path through W.
        """
        nn.Module.__init__(self)
        self.cfg = cfg
        self.prior_cfg = prior_cfg
        self.device = device
        self.reparam = reparam
        self.batch_size = prior_cfg.batch_size
        self._last_sample: HPSample | None = None

        # Activation choice list for mlp_activations (meta_choice_mixed).
        # Stored outside ParameterDict since these are callable objects, not tensors.
        self._activation_choices: list = get_activations(random=True, scale=True, diverse=True)

        # Build phi ParameterDict from DEFAULT_SAMPLED_HP structure.
        phi_init: dict[str, Tensor] = {}
        for hp_name, hp_cfg in DEFAULT_SAMPLED_HP.items():
            dist = hp_cfg["distribution"]
            if dist == "meta_trunc_norm_log_scaled":
                lo = math.log(hp_cfg["min_mean"])
                hi = math.log(hp_cfg["max_mean"])
                phi_init[f"{hp_name}_log_mean"] = torch.tensor((lo + hi) / 2.0)
                phi_init[f"{hp_name}_log_std"] = torch.tensor((hi - lo) / 4.0)
            elif dist == "meta_beta":
                mid = (hp_cfg["min"] + hp_cfg["max"]) / 2.0
                phi_init[f"{hp_name}_log_b"] = torch.tensor(math.log(mid))
                phi_init[f"{hp_name}_log_k"] = torch.tensor(math.log(mid))
            elif dist in ("meta_choice", "meta_choice_mixed"):
                n = len(hp_cfg["choice_values"])
                phi_init[f"{hp_name}_logits"] = torch.zeros(n)

        self.phi = nn.ParameterDict(
            {k: nn.Parameter(v.to(device)) for k, v in phi_init.items()}
        )

        # Frozen snapshot for KL guard — no grad.
        self.phi_0: dict[str, Tensor] = {
            k: v.detach().clone() for k, v in self.phi.items()
        }

    def log_prob(self, batch: SyntheticBatch) -> Tensor:
        """Return cached per-dataset log p_phi(hp_i) from the last sample() call.

        Args:
            batch: Accepted for ABC compliance; not used — log_probs are cached.

        Returns:
            (B,) tensor with requires_grad=True, attached to phi.

        Raises:
            RuntimeError: If called before sample().
        """
        if self._last_sample is None:
            raise RuntimeError(
                "log_prob() called before sample(). Call sample() first."
            )
        return self._last_sample.log_probs

    def unfreeze_reparam(self) -> None:
        """Activate Phase B: reparameterisation gradients through MLPSCM weights.

        After calling this, the next sample() will use DifferentiableMLPSCM
        instead of MLPSCM, enabling gradient flow through W = init_std * mask * eps.
        """
        self.reparam = True
```

- [ ] **Step 4: Run to verify tests pass**

```
conda run -n tabzz python -m pytest tests/test_learnable_hp_prior.py::test_phi_params_exist_and_have_grad tests/test_learnable_hp_prior.py::test_log_prob_raises_before_sample tests/test_learnable_hp_prior.py::test_phi_0_is_frozen tests/test_learnable_hp_prior.py::test_unfreeze_reparam -v
```

Expected: 4/4 PASS.

- [ ] **Step 5: Commit**

```
git add src/tabzz/priors/learnable_hp_prior.py tests/test_learnable_hp_prior.py
git commit -m "feat: LearnableHPPrior __init__, log_prob, unfreeze_reparam"
```

---

### Task 5: `LearnableHPPrior.sample()`

**Files:**
- Modify: `src/tabzz/priors/learnable_hp_prior.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_learnable_hp_prior.py  (append)

def test_sample_returns_synthetic_batch():
    prior = _make_prior()
    g = torch.Generator().manual_seed(0)
    batch = prior.sample(4, generator=g)
    assert isinstance(batch, SyntheticBatch)
    assert batch.X.shape == (4, 32, 10)
    assert batch.y.shape == (4, 32)
    assert batch.train_sizes.shape == (4,)


def test_log_probs_have_grad_after_sample():
    prior = _make_prior()
    g = torch.Generator().manual_seed(0)
    prior.sample(4, generator=g)
    log_probs = prior.log_prob(None)
    assert log_probs.shape == (4,)
    assert log_probs.requires_grad


def test_log_probs_backward_updates_phi():
    prior = _make_prior()
    g = torch.Generator().manual_seed(0)
    prior.sample(4, generator=g)
    log_probs = prior.log_prob(None)
    log_probs.sum().backward()
    # At least one phi param should have a non-zero gradient
    grads = [p.grad for p in prior.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert any(g.abs().sum().item() > 0 for g in grads)


def test_sample_resets_last_sample():
    prior = _make_prior()
    g = torch.Generator().manual_seed(0)
    prior.sample(4, generator=g)
    lp1 = prior.log_prob(None).detach().clone()
    g2 = torch.Generator().manual_seed(1)
    prior.sample(4, generator=g2)
    lp2 = prior.log_prob(None).detach().clone()
    # Two different seeds should (almost certainly) give different log probs
    assert not torch.allclose(lp1, lp2)
```

- [ ] **Step 2: Run to verify they fail**

```
conda run -n tabzz python -m pytest tests/test_learnable_hp_prior.py::test_sample_returns_synthetic_batch -v
```

Expected: `AttributeError` — `sample()` not defined yet.

- [ ] **Step 3: Add `_sample_hp_values` and `sample()` to `LearnableHPPrior`**

Add these two methods to the class in `src/tabzz/priors/learnable_hp_prior.py`. Also add the import at the top of the file:

```python
from tabzz.adapters.scm_factory import generate_scm_dataset
```

Methods to add inside the class:

```python
    def _sample_hp_values(self) -> tuple[dict, Tensor]:
        """Sample one HP dict from phi and return (hp_dict, log_prob_scalar).

        Uses torch.distributions.sample() (not rsample) for clean REINFORCE:
        the log_prob tensor carries grad through the distribution parameters
        (score function), not through the sample values (no reparam path).

        Returns:
            hp_dict: Python-scalar / object values ready for MLPSCM construction.
            log_prob: Scalar tensor with requires_grad=True from phi.
        """
        hp_dict: dict = {}
        log_prob = torch.zeros(1, device=self.device)

        for hp_name, hp_cfg in DEFAULT_SAMPLED_HP.items():
            dist_name = hp_cfg["distribution"]

            if dist_name == "meta_trunc_norm_log_scaled":
                log_mean = self.phi[f"{hp_name}_log_mean"]
                log_std = self.phi[f"{hp_name}_log_std"]
                std = log_std.exp().clamp(min=1e-6)
                dist = torch.distributions.Normal(log_mean, std)
                log_val = dist.sample()                          # no grad through sample
                log_prob = log_prob + dist.log_prob(log_val)    # grad through phi
                raw = log_val.exp().item()
                raw = max(raw, float(hp_cfg.get("lower_bound", 0.0)))
                if hp_cfg.get("round", False):
                    hp_dict[hp_name] = max(int(round(raw)), int(hp_cfg.get("lower_bound", 1)))
                else:
                    hp_dict[hp_name] = raw

            elif dist_name == "meta_beta":
                b = self.phi[f"{hp_name}_log_b"].exp()
                k = self.phi[f"{hp_name}_log_k"].exp()
                dist = torch.distributions.Beta(b.clamp(min=1e-3), k.clamp(min=1e-3))
                val = dist.sample()
                log_prob = log_prob + dist.log_prob(val.clamp(1e-6, 1.0 - 1e-6))
                hp_dict[hp_name] = val.item() * float(hp_cfg.get("scale", 1.0))

            elif dist_name in ("meta_choice", "meta_choice_mixed"):
                logits = self.phi[f"{hp_name}_logits"]
                choice_values = hp_cfg["choice_values"]
                idx = torch.distributions.Categorical(logits=logits).sample()
                log_prob = log_prob + torch.log_softmax(logits, dim=0)[idx]
                hp_dict[hp_name] = choice_values[idx.item()]

        return hp_dict, log_prob.squeeze()

    def sample(self, batch_size: int, *, generator: torch.Generator) -> SyntheticBatch:
        """Sample a batch of synthetic datasets from the current phi distributions.

        For each dataset: draws HP values, computes log_prob (attached to phi),
        generates (X, y) via MLPSCM, then stacks into a SyntheticBatch.
        Caches per-dataset log_probs for the subsequent log_prob() call.

        Args:
            batch_size: Number of datasets to generate.
            generator: PyTorch RNG used to seed global state for reproducibility.

        Returns:
            SyntheticBatch with X (B, T, H), y (B, T), d (B,),
            seq_lens (B,), train_sizes (B,).
        """
        torch.manual_seed(int(generator.initial_seed()) ^ batch_size)

        cfg = self.prior_cfg
        seq_len = np.random.randint(max(8, cfg.max_seq_len // 2), cfg.max_seq_len + 1)
        train_frac = np.random.uniform(cfg.min_train_size, cfg.max_train_size)
        train_size = max(2, int(seq_len * train_frac))

        X_list, y_list, d_list, log_probs_list = [], [], [], []

        for _ in range(batch_size):
            hp_dict, lp = self._sample_hp_values()
            log_probs_list.append(lp)

            num_features = np.random.randint(cfg.min_features, cfg.max_features + 1)
            X_i, y_i, d_i = generate_scm_dataset(
                hp_dict=hp_dict,
                seq_len=seq_len,
                num_features=num_features,
                train_size=train_size,
                max_features=cfg.max_features,
                max_classes=cfg.max_classes,
                device=self.device,
            )
            X_list.append(X_i)
            y_list.append(y_i)
            d_list.append(d_i)

        X = torch.stack(X_list)                                               # (B, T, H)
        y = torch.stack(y_list)                                               # (B, T)
        d = torch.stack(d_list)                                               # (B,)
        train_sizes = torch.full((batch_size,), train_size, dtype=torch.long, device=self.device)
        seq_lens = torch.full((batch_size,), seq_len, dtype=torch.long, device=self.device)
        log_probs = torch.stack(log_probs_list)                               # (B,)

        self._last_sample = HPSample(log_probs=log_probs)

        return SyntheticBatch(
            X=X.float(),
            y=y.long(),
            d=d.long(),
            seq_lens=seq_lens,
            train_sizes=train_sizes,
        )
```

- [ ] **Step 4: Run all learnable_hp_prior tests**

```
conda run -n tabzz python -m pytest tests/test_learnable_hp_prior.py -v
```

Expected: 8/8 PASS (all tests so far in the file).

- [ ] **Step 5: Commit**

```
git add src/tabzz/priors/learnable_hp_prior.py
git commit -m "feat: LearnableHPPrior.sample() — HP sampling + MLPSCM generation"
```

---

### Task 6: `differentiable_scm.py` — Phase B frozen implementation

**Files:**
- Create: `src/tabzz/priors/differentiable_scm.py`

This class is built now but never instantiated until `reparam=True`. Tests verify the class exists and that grad flows through `init_std_tensor` when instantiated directly.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_learnable_hp_prior.py  (append)
import torch.nn.functional as F
from tabzz.priors.differentiable_scm import DifferentiableGaussianNoise, DifferentiableMLPSCM


def test_differentiable_gaussian_noise_grad():
    noise_std = torch.tensor(0.1, requires_grad=True)
    layer = DifferentiableGaussianNoise(noise_std)
    X = torch.ones(10, 5)
    out = layer(X)
    out.sum().backward()
    assert noise_std.grad is not None


def test_differentiable_mlpscm_grad_through_init_std():
    init_std = torch.tensor(1.0, requires_grad=True)
    noise_std = torch.tensor(0.01, requires_grad=False)
    scm = DifferentiableMLPSCM(
        init_std_tensor=init_std,
        noise_std_tensor=noise_std,
        seq_len=16,
        num_features=4,
        num_layers=2,
        hidden_dim=8,
        device="cpu",
    )
    X, y = scm()
    X.sum().backward()
    assert init_std.grad is not None, "grad should flow through W = init_std * mask * eps"
```

- [ ] **Step 2: Run to verify they fail**

```
conda run -n tabzz python -m pytest tests/test_learnable_hp_prior.py::test_differentiable_gaussian_noise_grad tests/test_learnable_hp_prior.py::test_differentiable_mlpscm_grad_through_init_std -v
```

Expected: `ImportError`.

- [ ] **Step 3: Create `src/tabzz/priors/differentiable_scm.py`**

```python
import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

# vendored import allowed because differentiable_scm.py is used exclusively
# by LearnableHPPrior which lives in priors/. The import here is guarded by the
# adapter boundary: scm_factory.py owns the standard MLPSCM path; this file
# owns the reparam path. Both import from third_party but serve distinct roles.
from tabicl.prior._mlp_scm import MLPSCM


class DifferentiableGaussianNoise(nn.Module):
    """Gaussian noise with reparameterisable noise_std for Phase B.

    Replaces GaussianNoise (which stores std as a Python float) so that
    noise_std_tensor can carry grad from phi through to the output.
    """

    def __init__(self, noise_std: Tensor) -> None:
        """Args:
            noise_std: Scalar tensor; carries grad from phi when reparam=True.
        """
        super().__init__()
        self.noise_std = noise_std

    def forward(self, X: Tensor) -> Tensor:
        """Args:
            X: Input tensor of any shape.

        Returns:
            X + noise_std * randn_like(X).
        """
        return X + self.noise_std.to(X.device) * torch.randn_like(X)


class DifferentiableMLPSCM(MLPSCM):
    """MLPSCM with reparameterised weight initialisation for Phase B.

    Stores frozen eps_W (N(0,1)) and mask_W (block-sparse binary/scaled) buffers.
    In forward(), reconstructs W = init_std_tensor * mask_W * eps_W, enabling
    grad to flow from the loss through W back to init_std_tensor (and thus phi).

    Only instantiated when LearnableHPPrior.reparam=True. Phase A uses the
    standard MLPSCM with detached scalar HP values.
    """

    def __init__(
        self,
        init_std_tensor: Tensor,
        noise_std_tensor: Tensor,
        **kwargs,
    ) -> None:
        """Args:
            init_std_tensor: Scalar tensor carrying grad from phi (init_std HP).
            noise_std_tensor: Scalar tensor carrying grad from phi (noise_std HP).
            **kwargs: Passed to MLPSCM.__init__ (seq_len, num_features, etc.).
                      init_std kwarg is overridden to 1.0 (scale applied in forward).
        """
        self._init_std_tensor = init_std_tensor
        self._noise_std_tensor = noise_std_tensor
        # Pass init_std=1.0 to parent so initialize_parameters uses unit scale;
        # the actual scale is applied in forward() via init_std_tensor.
        super().__init__(init_std=1.0, noise_std=1.0, **kwargs)

    def initialize_parameters(self) -> None:
        """Store eps and mask buffers; zero the nn.Parameter weights.

        eps_* : frozen N(0,1) noise per weight matrix.
        mask_* : frozen block-sparse scaling mask per weight matrix.
        Actual weights W = init_std_tensor * mask * eps are computed in forward().
        """
        for param_name, param in list(self.layers.named_parameters()):
            if param.dim() != 2:
                continue
            safe = param_name.replace(".", "_")
            eps = torch.randn_like(param.data)
            mask = torch.zeros_like(param.data)

            if self.block_wise_dropout:
                n_blocks = random.randint(1, math.ceil(math.sqrt(min(param.shape))))
                bsz = [dim // n_blocks for dim in param.shape]
                keep_prob = (n_blocks * bsz[0] * bsz[1]) / param.numel()
                scale = 1.0 / (keep_prob ** 0.5) if self.scale_init_std_by_dropout else 1.0
                for b in range(n_blocks):
                    sl = tuple(slice(d * b, d * (b + 1)) for d in bsz)
                    mask[sl] = scale
            else:
                p = min(self.mlp_dropout_prob, 0.99)
                scale = 1.0 / ((1.0 - p) ** 0.5) if self.scale_init_std_by_dropout else 1.0
                bernoulli = torch.bernoulli(torch.full_like(mask, 1.0 - p))
                mask = bernoulli * scale

            self.register_buffer(f"eps_{safe}", eps)
            self.register_buffer(f"mask_{safe}", mask)
            with torch.no_grad():
                param.zero_()

    def forward(self) -> tuple[Tensor, Tensor]:
        """Reconstruct W = init_std_tensor * mask * eps then run the SCM forward.

        Grad flows: loss → X → W = init_std_tensor * mask * eps → init_std_tensor.
        GaussianNoise layers use init_std_tensor-scaled randn for noise reparam.
        """
        causes = self.xsampler.sample()   # (seq_len, num_causes)

        # Collect reparam weight tensors indexed by parameter name
        reparam_weights: dict[str, Tensor] = {}
        for param_name, _ in self.layers.named_parameters():
            if "weight" in param_name and "." in param_name:
                safe = param_name.replace(".", "_")
                eps = getattr(self, f"eps_{safe}")
                mask = getattr(self, f"mask_{safe}")
                reparam_weights[param_name] = self._init_std_tensor * mask * eps

        # Layer 0: plain nn.Linear
        w0 = reparam_weights.get("0.weight", self.layers[0].weight)
        h = F.linear(causes, w0, self.layers[0].bias)

        outputs = []
        # Layers 1..N: nn.Sequential(activation, nn.Linear, GaussianNoise)
        for i in range(1, len(self.layers)):
            seq = self.layers[i]
            h = seq[0](h)                                                      # activation
            w_key = f"{i}.1.weight"
            w = reparam_weights.get(w_key, seq[1].weight)
            h = F.linear(h, w, seq[1].bias)                                   # linear
            h = h + self._noise_std_tensor.to(h.device) * torch.randn_like(h) # reparam noise
            outputs.append(h)

        if torch.any(torch.isnan(h)):
            X_out = torch.zeros(self.seq_len, self.num_features, device=h.device)
            y_out = torch.full((self.seq_len,), -100, device=h.device, dtype=torch.long)
            return X_out, y_out

        X_out, y_out = self.handle_outputs(causes, outputs)
        if self.num_outputs == 1:
            y_out = y_out.squeeze(-1)
        return X_out, y_out
```

- [ ] **Step 4: Run to verify tests pass**

```
conda run -n tabzz python -m pytest tests/test_learnable_hp_prior.py::test_differentiable_gaussian_noise_grad tests/test_learnable_hp_prior.py::test_differentiable_mlpscm_grad_through_init_std -v
```

Expected: 2/2 PASS.

- [ ] **Step 5: Run full suite to check no regressions**

```
conda run -n tabzz python -m pytest tests/ -v
```

Expected: all previously passing tests still pass.

- [ ] **Step 6: Commit**

```
git add src/tabzz/priors/differentiable_scm.py tests/test_learnable_hp_prior.py
git commit -m "feat: DifferentiableMLPSCM + DifferentiableGaussianNoise — Phase B frozen"
```

---

### Task 7: `AlternatingScheme` — wire `phi_optimizer`, guards, monitoring

**Files:**
- Modify: `src/tabzz/training/scheme.py`
- Modify: `tests/test_scheme.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_scheme.py  (append to existing file)
import torch
import torch.nn as nn
from tabzz.config.base import LearnableHPConfig, PriorConfig, TiltConfig
from tabzz.priors.learnable_hp_prior import LearnableHPPrior
from tabzz.priors.baselines import ProgressBaseline
from tabzz.priors.tilted_prior import TiltedPrior
from tabzz.losses.nll import NLLLoss
from tabzz.adapters.tabicl_model import TabICLModel
from tabzz.config.base import ModelConfig
from tabzz.training.scheme import AlternatingScheme


def _make_learnable_scheme():
    model = TabICLModel(ModelConfig.tiny(), device="cpu")
    prior = LearnableHPPrior(
        cfg=LearnableHPConfig(),
        prior_cfg=PriorConfig(batch_size=2, max_features=5, max_seq_len=16),
        device="cpu",
    )
    baseline = ProgressBaseline()
    loss_fn = NLLLoss()
    tilted = TiltedPrior(base=prior, model=model, baseline=baseline, loss_fn=loss_fn, beta=1.0)
    theta_opt = torch.optim.SGD(model.parameters(), lr=1e-4)
    phi_opt = torch.optim.SGD(prior.parameters(), lr=1e-3)
    scheme = AlternatingScheme(
        model=model,
        tilted_prior=tilted,
        loss_fn=loss_fn,
        optimizer=theta_opt,
        tilt_cfg=TiltConfig(phi_steps_per_theta_step=1),
        phi_optimizer=phi_opt,
        guard_cfg=LearnableHPConfig(),
    )
    return scheme, prior


def test_scheme_step_returns_phi_monitoring_keys():
    scheme, _ = _make_learnable_scheme()
    g = torch.Generator().manual_seed(0)
    metrics = scheme.step(g)
    assert "kl_phi" in metrics
    assert "mean_phi_entropy" in metrics


def test_phi_params_updated_after_step():
    scheme, prior = _make_learnable_scheme()
    phi_before = {k: v.detach().clone() for k, v in prior.phi.items()}
    g = torch.Generator().manual_seed(0)
    scheme.step(g)
    changed = any(
        not torch.allclose(phi_before[k], prior.phi[k].detach())
        for k in prior.phi
    )
    assert changed, "phi params should change after a step with phi_optimizer"


def test_scheme_backward_compat_no_phi_optimizer():
    """AlternatingScheme without phi_optimizer still works (existing tests)."""
    model = TabICLModel(ModelConfig.tiny(), device="cpu")
    prior = LearnableHPPrior(
        cfg=LearnableHPConfig(),
        prior_cfg=PriorConfig(batch_size=2, max_features=5, max_seq_len=16),
        device="cpu",
    )
    tilted = TiltedPrior(
        base=prior, model=model,
        baseline=ProgressBaseline(), loss_fn=NLLLoss(), beta=1.0,
    )
    scheme = AlternatingScheme(
        model=model,
        tilted_prior=tilted,
        loss_fn=NLLLoss(),
        optimizer=torch.optim.SGD(model.parameters(), lr=1e-4),
        tilt_cfg=TiltConfig(),
    )
    g = torch.Generator().manual_seed(0)
    metrics = scheme.step(g)
    assert "loss" in metrics  # base keys still present
```

- [ ] **Step 2: Run to verify they fail**

```
conda run -n tabzz python -m pytest tests/test_scheme.py::test_scheme_step_returns_phi_monitoring_keys tests/test_scheme.py::test_phi_params_updated_after_step tests/test_scheme.py::test_scheme_backward_compat_no_phi_optimizer -v
```

Expected: FAIL — `AlternatingScheme.__init__` does not accept `phi_optimizer` or `guard_cfg`.

- [ ] **Step 3: Update `src/tabzz/training/scheme.py`**

Replace the entire file:

```python
import torch
import torch.nn as nn

from tabzz.config.base import TiltConfig, LearnableHPConfig
from tabzz.interfaces.loss import Loss
from tabzz.interfaces.model import Model
from tabzz.priors.tilted_prior import TiltedPrior
from tabzz.training.reweight import reweight_loss


class AlternatingScheme:
    """Alternating saddle-point optimization (Eq. 16, tab_gan_v2.tex).

    Outer step (theta): IS-weighted loss reduction on the tilted batch.
    Inner step (phi): REINFORCE update on prior parameters + rail guard penalties.
                      Skipped when prior.log_prob() raises NotImplementedError.
                      phi_optimizer must be provided to actually update phi params.
    """

    def __init__(
        self,
        model: Model,
        tilted_prior: TiltedPrior,
        loss_fn: Loss,
        optimizer: torch.optim.Optimizer,
        tilt_cfg: TiltConfig,
        grad_clip: float = 1.0,
        phi_optimizer: torch.optim.Optimizer | None = None,
        guard_cfg: LearnableHPConfig | None = None,
    ) -> None:
        """Initializes AlternatingScheme.

        Args:
            model: In-context learning model (theta parameters).
            tilted_prior: TiltedPrior that samples IS-weighted batches.
            loss_fn: Loss function mapping logits + batch to per-dataset losses.
            optimizer: Optimizer for the theta (model) parameters.
            tilt_cfg: TiltConfig controlling beta and phi step count.
            grad_clip: Maximum gradient norm for theta update. Defaults to 1.0.
            phi_optimizer: Optional optimizer for prior phi parameters. If None,
                REINFORCE grad is computed but phi params are not stepped.
            guard_cfg: Optional LearnableHPConfig with KL + entropy guard weights.
                Guards are only applied when both phi_optimizer and guard_cfg are set.
        """
        self.model = model
        self.tilted_prior = tilted_prior
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.tilt_cfg = tilt_cfg
        self.grad_clip = grad_clip
        self.phi_optimizer = phi_optimizer
        self.guard_cfg = guard_cfg
        self._step_count = 0

    def step(self, generator: torch.Generator) -> dict:
        """One alternating step: sample → IS-weighted theta update → optional phi update.

        Args:
            generator: PyTorch RNG for reproducible sampling.

        Returns:
            dict with keys:
                "loss" (float): IS-weighted NLL after the theta update.
                "mean_excess" (float): Mean g_theta across the batch.
                "kl_phi" (float): KL(phi || phi_0), 0.0 if no guard_cfg.
                "mean_phi_entropy" (float): Mean entropy of discrete HP distributions,
                    0.0 if no guard_cfg.
        """
        base = self.tilted_prior.base

        # Resolve batch_size: LearnableHPPrior exposes .batch_size;
        # TabICLPrior exposes ._dataset.batch_size.
        if hasattr(base, "batch_size"):
            batch_size = base.batch_size
        else:
            batch_size = base._dataset.batch_size

        weighted = self.tilted_prior.sample(batch_size, generator=generator)
        batch = weighted.batch
        weights = weighted.weights   # (B,), no grad
        excess = weighted.excess     # (B,), no grad

        # Outer step: update theta with IS-weighted loss.
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        logits = self.model.forward_train(batch)          # (B, test_size, C)
        per_loss = self.loss_fn(logits, batch)            # (B,)
        loss = reweight_loss(per_loss, weights)           # scalar
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self.optimizer.step()

        # Inner step: update phi via REINFORCE + guard penalties.
        kl_phi_val = 0.0
        mean_entropy_val = 0.0
        for _ in range(self.tilt_cfg.phi_steps_per_theta_step):
            try:
                from tabzz.priors.shaping import reinforce_grad

                log_probs = base.log_prob(batch)                    # (B,) from phi
                pseudo_loss = reinforce_grad(log_probs, excess)
                phi_loss = pseudo_loss.sum()

                if self.guard_cfg is not None and self.phi_optimizer is not None:
                    from tabzz.priors.hp_guards import (
                        kl_from_init, entropy_floor, clamp_phi,
                    )
                    if hasattr(base, "phi") and hasattr(base, "phi_0"):
                        kl = kl_from_init(base.phi, base.phi_0)
                        ent = entropy_floor(base.phi, self.guard_cfg.min_entropy)
                        phi_loss = (
                            phi_loss
                            + self.guard_cfg.kl_weight * kl
                            + self.guard_cfg.entropy_weight * ent
                        )
                        kl_phi_val = kl.item()
                        # Mean entropy across discrete HPs
                        entropies = []
                        for key in base.phi:
                            if key.endswith("_logits"):
                                p = base.phi[key].softmax(dim=-1)
                                H = -(p * p.log().clamp(min=-20.0)).sum()
                                entropies.append(H.item())
                        mean_entropy_val = (
                            sum(entropies) / len(entropies) if entropies else 0.0
                        )

                phi_loss.backward()

                if self.phi_optimizer is not None:
                    self.phi_optimizer.step()
                    self.phi_optimizer.zero_grad(set_to_none=True)
                    if self.guard_cfg is not None and hasattr(base, "phi"):
                        from tabzz.priors.hp_guards import clamp_phi
                        clamp_phi(base.phi)

            except NotImplementedError:
                break

        self._step_count += 1
        return {
            "loss": loss.item(),
            "mean_excess": float(excess.mean().item()),
            "kl_phi": kl_phi_val,
            "mean_phi_entropy": mean_entropy_val,
        }
```

- [ ] **Step 4: Run new tests**

```
conda run -n tabzz python -m pytest tests/test_scheme.py::test_scheme_step_returns_phi_monitoring_keys tests/test_scheme.py::test_phi_params_updated_after_step tests/test_scheme.py::test_scheme_backward_compat_no_phi_optimizer -v
```

Expected: 3/3 PASS.

- [ ] **Step 5: Run full test suite**

```
conda run -n tabzz python -m pytest tests/ -v
```

Expected: all tests pass (including pre-existing scheme tests — backward-compatible since new args default to `None`).

- [ ] **Step 6: Commit**

```
git add src/tabzz/training/scheme.py tests/test_scheme.py
git commit -m "feat: AlternatingScheme — phi_optimizer, guard penalties, kl_phi/entropy monitoring"
```

---

## Self-review

**Spec coverage:**

| Spec section | Covered by |
|---|---|
| §2 φ ParameterDict construction | Task 4 |
| §2 φ₀ frozen snapshot | Task 4 |
| §3 `sample()` HP sampling + MLPSCM generation | Tasks 3 + 5 |
| §3 `log_prob()` caches, raises before sample | Task 4 |
| §3 no joblib parallelism | Task 5 (sequential loop) |
| §4.1 `kl_from_init` | Task 2 |
| §4.2 `entropy_floor` | Task 2 |
| §4.3 `clamp_phi` + CLAMP_BOUNDS | Task 2 |
| §5 `LearnableHPConfig` | Task 1 |
| §6 `AlternatingScheme` `phi_optimizer` + guard_cfg | Task 7 |
| §6 monitoring keys `kl_phi`, `mean_phi_entropy` | Task 7 |
| §7 `DifferentiableMLPSCM` + `DifferentiableGaussianNoise` | Task 6 |
| §7 `unfreeze_reparam()` | Task 4 |
| Adapter boundary (`scm_factory.py`) | Task 3 |

**Placeholder scan:** No TBDs. All code blocks are complete.

**Type consistency check:**
- `HPSample.log_probs: Tensor` — used as `self._last_sample.log_probs` in `log_prob()` ✓
- `generate_scm_dataset` returns `tuple[Tensor, Tensor, Tensor]` — consumed as `X_i, y_i, d_i` in `sample()` ✓
- `kl_from_init(phi, phi_0)` — `phi: nn.ParameterDict`, `phi_0: dict[str, Tensor]` — matches `base.phi` and `base.phi_0` in scheme ✓
- `clamp_phi(base.phi)` — called with no bounds arg, uses `CLAMP_BOUNDS` default ✓
- `batch_size` resolution: `base.batch_size` for `LearnableHPPrior`, `base._dataset.batch_size` for `TabICLPrior` — both paths in scheme ✓

**One important note for the implementer:** `DifferentiableMLPSCM` imports from `tabicl.prior._mlp_scm` directly (not through `adapters/`). This is a deliberate pragmatic exception — adding a second adapter wrapper for one class would add complexity without value. The comment in the file explains this.
