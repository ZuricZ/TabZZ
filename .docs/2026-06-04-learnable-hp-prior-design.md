# Learnable HP Prior Design Spec

**Date:** 2026-06-04
**Status:** Approved
**Depends on:** Direction 1 foundation (AlternatingScheme, reinforce_grad, TiltedPrior)

---

## 1. Goal

Replace the fixed `TabICLPrior` (static HP distributions) with a `LearnableHPPrior` whose
meta-distribution parameters φ are updated during training. The adversarial loop already
tilts the *dataset-level* sampling distribution via SNIS; this extends the tilt one level
up to the *HP-level* sampling distribution that controls what kinds of datasets get
generated at all.

Two gradient paths, one activated now and one frozen:

- **Phase A (active):** REINFORCE — all φ (continuous + discrete) updated via score-function
  estimator through the existing `reinforce_grad` infrastructure.
- **Phase B (frozen, `reparam=False`):** Reparameterization — continuous φ additionally
  receive low-variance gradients flowing through MLPSCM weight initialization.
  Activate by constructing `LearnableHPPrior(reparam=True)`.

---

## 2. What φ is

φ is an `nn.ParameterDict` with one entry per HP in `DEFAULT_SAMPLED_HP`. Each HP gets
parameters matching its meta-distribution family:

| HP | Meta-dist | φ params |
|---|---|---|
| `init_std`, `noise_std` | `meta_trunc_norm_log_scaled` | `log_mean`, `log_std` (2 scalars each) |
| `num_layers`, `num_causes`, `hidden_dim` | `meta_trunc_norm_log_scaled` | `log_mean`, `log_std` (2 scalars each) |
| `mlp_dropout_prob` | `meta_beta` | `log_b`, `log_k` (log-space for positivity) |
| `mlp_activations` | `meta_choice_mixed` | weight logits (one per activation option) |
| `block_wise_dropout`, `is_causal`, `y_is_effect`, `in_clique`, `sort_features`, `pre_sample_cause_stats`, `pre_sample_noise_std`, `multiclass_type`, `sampling` | `meta_choice` | weight logits (one per option) |

All φ start `requires_grad=True`. REINFORCE updates all of them via `log_prob`.
The reparam path (Phase B) adds a second gradient route for the continuous HPs — it is
blocked by `.detach()` on HP tensors before MLPSCM init when `reparam=False`.

φ₀ is a frozen snapshot (no-grad copy) taken at `LearnableHPPrior.__init__` time,
used by the KL guard.

---

## 3. `LearnableHPPrior(Prior)`

**File:** `src/tabzz/priors/learnable_hp_prior.py`

```python
class HPSample:
    """Per-dataset HP values and their log-probs under current φ."""
    hp_values: list[dict]   # length B; each dict maps HP name → sampled value
    log_probs: Tensor       # (B,) log p_φ(hp_i), requires_grad from φ

class LearnableHPPrior(Prior):
    def __init__(self, cfg: LearnableHPConfig, device: str = "cpu", reparam: bool = False)
    def sample(self, batch_size: int, *, generator: torch.Generator) -> SyntheticBatch
    def log_prob(self, batch: SyntheticBatch) -> Tensor   # (B,), returns cached log_probs
    def unfreeze_reparam(self) -> None                    # sets reparam=True
```

**`sample()` steps:**
1. For each dataset `i` in `[0, batch_size)`:
   a. Draw HP values from current φ distributions using `torch.distributions`
      (Normal in log-space for `meta_trunc_norm_log_scaled`, Beta for `meta_beta`,
      Categorical for `meta_choice` / `meta_choice_mixed`)
   b. Compute `log p_φ(hp_i)` as sum of per-HP log-probs
   c. If `reparam=False`: `.detach()` continuous HP tensors before MLPSCM init
   d. Instantiate `MLPSCM(**hp_values)` (or `DifferentiableMLPSCM` if `reparam=True`)
   e. Call `forward()` → `(X, y)`
2. Cache `HPSample(hp_values, log_probs)` as `self._last_sample`
3. Stack results → `SyntheticBatch`

**`log_prob(batch)`:** returns `self._last_sample.log_probs` — no recomputation. The
batch argument is accepted for ABC compliance but not used (the same φ produced this batch).
Callers must always call `sample()` before `log_prob()`. Calling `log_prob()` without a
preceding `sample()` raises `RuntimeError`.

**Group structure:** one HP sample per dataset (no group sharing). The original group
sharing is an efficiency optimisation that conflicts with per-dataset log_prob bookkeeping.
Can be re-introduced later.

**No `joblib` parallelism:** datasets generated sequentially (required for autograd graph
integrity when `reparam=True`; kept consistent when `reparam=False` for simplicity).

---

## 4. Rail guards

**File:** `src/tabzz/priors/hp_guards.py`

Three independent guards, all returning scalar penalty tensors.

### 4.1 KL penalty

```python
def kl_from_init(phi: nn.ParameterDict, phi_0: dict[str, Tensor]) -> Tensor
```

Closed-form KL per HP, summed:
- Continuous (Normal in log-space): `KL(N(μ,σ) ‖ N(μ₀,σ₀))` = `log(σ₀/σ) + (σ²+(μ-μ₀)²)/(2σ₀²) - 0.5`
- Discrete (Categorical): `KL(Cat(p) ‖ Cat(p₀))` = `Σ p_k log(p_k / p₀_k)`

Scaled by `LearnableHPConfig.kl_weight` (default `0.1`).

### 4.2 Entropy floor

```python
def entropy_floor(phi: nn.ParameterDict, min_entropy: float) -> Tensor
```

Applies to discrete HPs only. `Σ max(0, min_H - H(Cat(p)))` over all categoricals.
Prevents activation type or structural choices collapsing to a single option.
Default `min_entropy = 0.3` nats.

### 4.3 Hard clamps

```python
def clamp_phi(phi: nn.ParameterDict, bounds: dict[str, tuple[float, float]]) -> None
```

Called after every phi optimizer step. In-place `.data.clamp_()` on log-space continuous
params to keep sampled HP values in their original valid ranges:
- `init_std` ∈ [0.01, 10.0]
- `noise_std` ∈ [0.0001, 0.3]
- `num_layers` ∈ [2, 12], `num_causes` ∈ [1, 20], `hidden_dim` ∈ [4, 256]
- `mlp_dropout_prob` ∈ [0.0, 0.99]

---

## 5. Config

**File:** `src/tabzz/config/base.py` — add `LearnableHPConfig` dataclass

```python
@dataclass
class LearnableHPConfig:
    phi_lr: float = 1e-3           # separate from theta lr (typically 10x higher)
    kl_weight: float = 0.1
    entropy_weight: float = 0.1
    min_entropy: float = 0.3       # nats; minimum entropy for discrete HP distributions
    reparam: bool = False          # Phase B gate
```

---

## 6. `AlternatingScheme` changes

**File:** `src/tabzz/training/scheme.py`

Two new `__init__` arguments (both optional, backward compatible):
- `phi_optimizer: torch.optim.Optimizer | None = None`
- `guard_cfg: LearnableHPConfig | None = None`

Updated inner phi step:

```python
for _ in range(self.tilt_cfg.phi_steps_per_theta_step):
    try:
        log_probs = self.tilted_prior.base.log_prob(weighted.batch)  # (B,)
        pseudo_loss = reinforce_grad(log_probs, excess)
        phi_loss = pseudo_loss.sum()
        if self.guard_cfg and self.phi_optimizer:
            base = self.tilted_prior.base
            phi_loss = phi_loss \
                + self.guard_cfg.kl_weight * kl_from_init(base.phi, base.phi_0) \
                + self.guard_cfg.entropy_weight * entropy_floor(base.phi, self.guard_cfg.min_entropy)
        phi_loss.backward()
        if self.phi_optimizer:
            self.phi_optimizer.step()
            self.phi_optimizer.zero_grad(set_to_none=True)
            clamp_phi(self.tilted_prior.base.phi)
    except NotImplementedError:
        break
```

`step()` return dict gains two monitoring keys:
- `"kl_phi"`: current KL(φ ‖ φ₀) scalar
- `"mean_phi_entropy"`: mean entropy across discrete HP distributions

---

## 7. Phase B — `DifferentiableMLPSCM` [frozen, `reparam=False`]

**File:** `src/tabzz/priors/differentiable_scm.py`

Built now, activated by `LearnableHPPrior(reparam=True)`.

Subclasses `MLPSCM`, overrides:

1. **`initialize_parameters`** — stores frozen `ε_W` buffers (`register_buffer`) instead of
   calling `nn.init.normal_`. Actual weights are not stored as `nn.Parameter`; they are
   computed in `forward`.

2. **`forward`** — reconstructs `W = init_std_tensor * mask * ε_W` from the tensor
   `init_std_tensor` (passed in, carries grad from φ), then proceeds identically to parent.

`DifferentiableGaussianNoise` replaces `GaussianNoise`:
- Current: `X + torch.normal(torch.zeros_like(X), self.std)` — `std` is a Python float
- Reparam: `X + noise_std_tensor * torch.randn_like(X)` — `noise_std_tensor` carries grad

When `reparam=True`, `n_jobs` is forced to `1` (autograd cannot cross `joblib` process
boundaries).

**Activation when ready:** `prior.unfreeze_reparam()` sets `self.reparam = True`,
rebuilds internal MLPSCM instances as `DifferentiableMLPSCM` on next `sample()` call.

---

## 8. Files changed / created

| File | Action |
|---|---|
| `src/tabzz/priors/learnable_hp_prior.py` | Create |
| `src/tabzz/priors/hp_guards.py` | Create |
| `src/tabzz/priors/differentiable_scm.py` | Create (frozen) |
| `src/tabzz/config/base.py` | Add `LearnableHPConfig` |
| `src/tabzz/training/scheme.py` | Add `phi_optimizer`, guard penalty, monitoring keys |
| `tests/test_learnable_hp_prior.py` | Create |
| `tests/test_hp_guards.py` | Create |

`TabICLPrior` is untouched — `LearnableHPPrior` is a drop-in replacement behind the
`Prior` ABC.

---

## 9. Composition with existing D1 loop

```
LearnableHPPrior (φ learnable)
    └── wrapped by TiltedPrior (SNIS weights on datasets)
            └── consumed by AlternatingScheme
                    ├── outer step: IS-weighted θ update
                    └── inner step: REINFORCE φ update + guards
```

Two levels of adversarial pressure:
1. Dataset level (existing): SNIS reweights which datasets the model trains on
2. HP level (new): REINFORCE shifts which *kinds* of datasets get generated

Both operate within KL budgets anchored to their respective reference distributions.
