# TabZZ — Claude Code Instructions

## Project overview

Research repo building regression upgrades over TabICL v2 (ICML 2026 SOTA tabular foundation model). Two directions: adversarial prior refinement (D1, complete) and better regression losses (D2, planned). See `.docs/2026-06-04-tabzz-design.md` for the full design spec.

---

## Repo rules

### Never touch third_party/

`third_party/tabicl/` is a pristine git subtree of upstream TabICL. Do not edit any file inside it. If vendored internals need changing, add an override in `src/tabzz/adapters/` instead.

### Only adapters/ may import from third_party/

No file outside `src/tabzz/adapters/` may contain `from tabicl` or `import tabicl`. This is the Adapter seam — the only place that breaks when upstream changes.

### Loss must return unreduced (B,)

`Loss.__call__` returns per-dataset losses of shape `(B,)`. No `.mean()` inside a Loss implementation. Reduction is the caller's responsibility (plain `.mean()` in `train_step`, SNIS-weighted sum in `reweight_loss`). Violating this breaks D1 × D2 composition.

---

## Code style

- Python 3.13. Use modern type syntax: `X | Y`, `list[X]`, `dict[K, V]`, `tuple[A, B]` — **never** `from __future__ import annotations`.
- Google-style docstrings (Args / Returns / Raises, indented 4 spaces).
- No comments unless the WHY is non-obvious to a reader unfamiliar with the paper.

---

## Architecture patterns

| Seam | Pattern | File |
|---|---|---|
| Swap losses / priors at runtime | **Strategy** | `interfaces/loss.py`, `interfaces/prior.py` |
| D1 wraps D2 without touching it | **Decorator** | `priors/tilted_prior.py` |
| Isolate vendored TabICL | **Adapter** | `adapters/` |
| IS reweighting hook | **Decorator** | `training/reweight.py` |
| Training entry point | **Facade** | `training/loop.py`, `training/scheme.py` |

When adding a new direction: implement `Loss` or `Prior` ABC, add an adapter in `adapters/` if a new base model is needed, add a config dataclass in `config/base.py`. No changes to existing files required.

---

## Key invariants

**`SyntheticBatch.train_sizes`** — always use `train_sizes.min()` to split train/test. Datasets within a batch may have different train sizes; using `min` prevents any test-row leakage.

**`TabICLModel.forward_train`** — calls `self.module._train_forward()` directly, bypassing `TabICL.forward()`. The public `forward()` dispatches to `InferenceManager` which performs device autodetection incompatible with training. This is intentional and must stay.

**`col_feature_group=False`** in `TabICLModel.__init__` — feature grouping is incompatible with passing a per-dataset active-feature count tensor `d`. Do not enable it.

**`TiltedPrior.sample`** — accesses `self.model.module.training` directly (not `self.model.training`) to save/restore TabICL's `nn.Module` training flag. This is because `TabICLModel` is not itself an `nn.Module`.

---

## Testing

```bash
conda run -n tabzz python -m pytest tests/ -v
```

49 tests, all CPU, ~20 seconds. Tests mock the heavy TabICL forward pass where needed — no GPU required to run the suite.

When adding a new module: write tests in `tests/test_<module_name>.py` before implementing. Follow the TDD pattern established in the existing test files.

---

## Direction status

| Direction | Status | Entry point |
|---|---|---|
| Foundation (baseline loop) | Complete | `training/loop.py` |
| D1 — Adversarial prior refinement | Complete (49/49 tests) | `training/scheme.py` |
| D2 — Better regression losses | Planned | `losses/` (to be added) |
| D1 × D2 compatibility unification | Planned (last) | Shared `ScoringRule` protocol |

D2 comes before unification. D1 × D2 composition is valid only when the loss is a strictly proper scoring rule (CRPS qualifies; heuristic ordinal CE does not — use `ProgressBaseline` as fallback in that case).

---

## Environment

- Conda env: `tabzz`
- PyTorch 2.10, CUDA 12.8
- Python 3.13
- Local GPU: RTX 3050 Ti Laptop (4 GB VRAM) — use `ModelConfig.tiny()` for local runs
- Cloud: H100 for full pretraining runs
