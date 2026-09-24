# φ-Reshaping Fidelity + Ablation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the D1 φ-player faithful to the paper's `shapingobj` (bind the trust-region KL coefficient to `1/β`; normalize the score term by `N`), then run the reshaping ablation (φ-on vs φ-frozen) judged on synthetic φ-drift diagnostics + a real held-out CRPS verdict.

**Architecture:** Two coupled one-line fixes in `AlternatingScheme.step`, extracted into a testable `_guard_penalty` helper + a `kl_scale` config field. A φ-on/φ-off config pair (`phi_lr=1e-3` vs `0.0`, same θ compute). Robust eval by sourcing the exact training `ModelConfig` from the config name (`--loaded-config`). Smoke locally, real pair on Kaggle T4.

**Tech Stack:** Python 3.13, PyTorch, existing `training/scheme/alternating.py`, `priors/shaping.py`, `priors/hp_guards.py`, `priors/learnable_hp_prior.py`, `experiments/paper1`, `experiments/tabarena`, `kaggle/push_run.py`.

## Global Constraints

- Python 3.13; modern type syntax (`X | Y`, `list[X]`); never `from __future__ import annotations`.
- Google-style docstrings; comments only where the WHY is non-obvious.
- `Loss.__call__` returns unreduced `(B,)`; reduction in the caller.
- Only `src/tabzz/adapters/` imports `tabicl`.
- `TiltedPrior.sample` toggles `self.model.module.training`.
- Reshaping model = from-scratch (`col_feature_group=False`, monotone head, `pretrained=False`, `lora_rank=0`); the D2 substrate (CRPS + monotone head) is fixed.
- Fast tests avoid the heavy TabICL forward; heavy ones get `@pytest.mark.slow`. Run `conda run -n tabzz python -m pytest tests/ -q`.
- Never commit `kaggle/**` (git-excluded) or `.docs/**` (git-ignored).

---

### Task 0: Branch setup

**Files:** none (git only).

- [ ] **Step 1: Create the branch off `tabpfn-reference`**

```bash
git checkout tabpfn-reference
git checkout -b feat/reshaping-fidelity
```

- [ ] **Step 2: Delete the three fully-merged stale branches**

```bash
git branch -D feat/pretrain-shaping rmse-regret feat/post-training
```

Expected: each prints `Deleted branch ... (was <sha>)`. (These are `+0` ahead of master — no unique work.)

---

### Task 1: Fidelity fixes — KL coeff = `kl_scale/β` and score term `/N`

**Files:**
- Modify: `src/tabzz/config/base.py` (`LearnableHPConfig`: `kl_weight` → `kl_scale`)
- Modify: `src/tabzz/training/scheme/alternating.py` (extract `_guard_penalty`; `.sum()`→`.mean()`)
- Test: `tests/test_shaping.py` (add mean-invariance + guard-scaling tests)

**Interfaces:**
- Consumes: `tabzz.priors.hp_guards.kl_from_init(phi, phi_0)`, `entropy_floor(phi, min_entropy)`; `reinforce_grad(log_probs, excess) -> Tensor (B,)`.
- Produces: `alternating._guard_penalty(phi, phi_0, guard_cfg, effective_beta) -> tuple[Tensor, Tensor]` returning `(penalty, kl)`; `LearnableHPConfig.kl_scale: float`.

- [ ] **Step 1: Rename the config field**

In `src/tabzz/config/base.py`, in `LearnableHPConfig`, replace:

```python
    kl_weight: float = 0.1
```

with:

```python
    kl_scale: float = 1.0  # multiplier on 1/beta for the trust-region KL penalty
    # (shapingobj coefficient is 1/beta; kl_scale=1.0 gives it exactly)
```

- [ ] **Step 2: Write the failing tests**

Append to `tests/test_shaping.py`:

```python
def test_reinforce_grad_mean_is_batch_size_invariant():
    """The correct (mean) reduction gives a batch-size-invariant phi gradient;
    replicating the batch leaves the mean gradient unchanged."""
    z = torch.tensor([-1.0, 0.0, 1.0, 2.0])
    phi = torch.tensor(0.0, requires_grad=True)
    log_probs = -0.5 * (z - phi) ** 2
    reinforce_grad(log_probs, z.clone()).mean().backward()
    g1 = phi.grad.clone()

    phi2 = torch.tensor(0.0, requires_grad=True)
    z2 = z.repeat(3)  # 3x the batch, same distribution
    log_probs2 = -0.5 * (z2 - phi2) ** 2
    reinforce_grad(log_probs2, z2.clone()).mean().backward()
    assert torch.isclose(phi2.grad, g1, atol=1e-5)


def test_guard_penalty_kl_scales_as_inverse_beta():
    """The trust-region KL term's phi-gradient scales as 1/effective_beta."""
    from tabzz.config.base import LearnableHPConfig, PriorConfig
    from tabzz.priors.learnable_hp_prior import LearnableHPPrior
    from tabzz.training.scheme.alternating import _guard_penalty

    prior = LearnableHPPrior(cfg=LearnableHPConfig(), prior_cfg=PriorConfig(task="regression"),
                             device="cpu")
    # Nudge phi off phi_0 so KL>0; zero the entropy term so only KL contributes.
    guard = LearnableHPConfig(kl_scale=1.0, entropy_weight=0.0)
    key = next(iter(prior.phi))
    with torch.no_grad():
        prior.phi[key] += 0.5

    def kl_grad_norm(beta):
        for p in prior.phi.values():
            if p.grad is not None:
                p.grad = None
        penalty, _ = _guard_penalty(prior.phi, prior.phi_0, guard, beta)
        penalty.backward()
        return sum(p.grad.norm().item() for p in prior.phi.values() if p.grad is not None)

    g1 = kl_grad_norm(1.0)
    g2 = kl_grad_norm(2.0)
    assert g1 > 0 and abs(g2 - g1 / 2.0) < 1e-4 * g1
```

- [ ] **Step 3: Run the tests to verify they fail**

Run: `conda run -n tabzz python -m pytest tests/test_shaping.py::test_guard_penalty_kl_scales_as_inverse_beta -q`
Expected: FAIL — `ImportError: cannot import name '_guard_penalty'`.

- [ ] **Step 4: Implement `_guard_penalty` and apply both fixes**

In `src/tabzz/training/scheme/alternating.py`, add a module-level helper (above the class):

```python
def _guard_penalty(phi, phi_0, guard_cfg, effective_beta):
    """Trust-region penalty for the phi update.

    The KL coefficient is 1/effective_beta (times kl_scale), so the trust region
    tracks the tilt temperature exactly as the paper's shapingobj specifies. The
    entropy floor is a separate rail (not part of shapingobj).

    Args:
        phi: Current prior meta-parameters (dict of tensors).
        phi_0: Initial meta-parameters.
        guard_cfg: LearnableHPConfig with kl_scale, entropy_weight, min_entropy.
        effective_beta: The tilt temperature this step.

    Returns:
        Tuple (penalty, kl) — the scalar penalty to add to phi_loss, and KL(phi||phi_0).
    """
    from tabzz.priors.hp_guards import entropy_floor, kl_from_init

    kl = kl_from_init(phi, phi_0)
    ent = entropy_floor(phi, guard_cfg.min_entropy)
    penalty = (guard_cfg.kl_scale / effective_beta) * kl + guard_cfg.entropy_weight * ent
    return penalty, kl
```

Then in `step()`, change the score reduction (`:170`):

```python
                phi_loss = -pseudo_loss.mean()
```

and replace the inline guard block (`:172-182`) with the helper call (keep the entropy-metric loop below it):

```python
                if self.guard_cfg is not None and self.phi_optimizer is not None:
                    if hasattr(base, "phi") and hasattr(base, "phi_0"):
                        penalty, kl = _guard_penalty(
                            base.phi, base.phi_0, self.guard_cfg, effective_beta
                        )
                        phi_loss = phi_loss + penalty
                        kl_phi_val = kl.item()
                        entropies = []
                        for key in base.phi:
                            if key.endswith("_logits"):
                                p = base.phi[key].softmax(dim=-1)
                                H = -(p * p.log().clamp(min=-20.0)).sum()
                                entropies.append(H.item())
                        mean_entropy_val = sum(entropies) / len(entropies) if entropies else 0.0
```

- [ ] **Step 5: Run the new tests + the scheme suite**

Run: `conda run -n tabzz python -m pytest tests/test_shaping.py -q && conda run -n tabzz python -m pytest tests/test_scheme.py tests/test_p5_saddle_polish.py -m '' -q`
Expected: all PASS (the saddle tests still pass with `.mean()` + `kl_scale/β`).

- [ ] **Step 6: Grep for any remaining `kl_weight` references**

Run: `conda run -n tabzz python -m pytest tests/ -q` and `grep -rn "kl_weight" src tests experiments`
Expected: full suite green; no `kl_weight` references remain (fix any that surface, e.g. in `hp_guards` docstrings or configs).

- [ ] **Step 7: Commit**

```bash
git add src/tabzz/config/base.py src/tabzz/training/scheme/alternating.py tests/test_shaping.py
git commit -m "fix(shaping): trust-region KL coeff = kl_scale/beta; score term normalized by N"
```

---

### Task 2: Reshaping ablation configs (`reshaping_on` / `reshaping_off`)

**Files:**
- Modify: `experiments/paper1/configs.py`
- Test: `tests/test_paper1_reshaping_configs.py`

**Interfaces:**
- Consumes: `_make_headline(name, *, prior, reward, loss, update, anchor, seeds, tiny)`, `CONFIGS`, `LearnableHPConfig`.
- Produces: `CONFIGS["reshaping_on"]`, `CONFIGS["reshaping_off"]` (+ `_tiny`) — `prior="learnable"`, `update="saddle"`, `loss="crps"`, `reward="regret"`; `on` has `learnable_hp_cfg.phi_lr=1e-3`, `off` has `phi_lr=0.0`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_paper1_reshaping_configs.py
import pytest

from experiments.paper1.configs import CONFIGS


@pytest.mark.parametrize("name", ["reshaping_on", "reshaping_off"])
def test_reshaping_configs_exist(name):
    cfg = CONFIGS[name]
    assert cfg.prior == "learnable"
    assert cfg.update == "saddle"
    assert cfg.loss == "crps"
    assert cfg.model_cfg.lora_rank == 0  # saddle = full model, no LoRA
    assert cfg.model_cfg.monotone_head is True  # D2 substrate
    assert CONFIGS[f"{name}_tiny"] is not None


def test_reshaping_on_updates_phi_off_frozen():
    assert CONFIGS["reshaping_on"].learnable_hp_cfg.phi_lr > 0.0
    assert CONFIGS["reshaping_off"].learnable_hp_cfg.phi_lr == 0.0
```

- [ ] **Step 2: Run it to verify failure**

Run: `conda run -n tabzz python -m pytest tests/test_paper1_reshaping_configs.py -q`
Expected: FAIL — `KeyError: 'reshaping_on'`.

- [ ] **Step 3: Add the configs**

In `experiments/paper1/configs.py`, `_make_headline` already builds `learnable_hp_cfg = LearnableHPConfig() if prior == "learnable" else None`. To let the two arms differ in `phi_lr`, add a `phi_lr` parameter to `_make_headline` and thread it into the `LearnableHPConfig`:

Find (in `_make_headline`):

```python
    learnable_hp_cfg: LearnableHPConfig | None = (
        LearnableHPConfig() if prior == "learnable" else None
    )
```

Replace with:

```python
    learnable_hp_cfg: LearnableHPConfig | None = (
        LearnableHPConfig(phi_lr=phi_lr) if prior == "learnable" else None
    )
```

and add `phi_lr: float = 1e-3` to the `_make_headline` signature (alongside `tiny`). Then append to `_FULL_SPECS`:

```python
    # -----------------------------------------------------------------
    # D1 reshaping ablation — phi-player on vs frozen (Section 5)
    # -----------------------------------------------------------------
    dict(name="reshaping_on", prior="learnable", reward="regret", loss="crps",
         update="saddle", anchor=0.0, seeds=[0, 1, 2], phi_lr=1e-3),
    dict(name="reshaping_off", prior="learnable", reward="regret", loss="crps",
         update="saddle", anchor=0.0, seeds=[0, 1, 2], phi_lr=0.0),
```

The `_FULL_SPECS` loop passes `**_kwargs` (minus name/seeds) to `_make_headline`, so `phi_lr` flows through. Confirm the loop forwards unknown keys (it does: `_kwargs = {k: v for k, v in _spec.items() if k not in ("name", "seeds")}`).

- [ ] **Step 4: Run the test**

Run: `conda run -n tabzz python -m pytest tests/test_paper1_reshaping_configs.py tests/test_experiment_configs.py -q`
Expected: PASS (the config-validation tests already accept `prior="learnable"`, `reward="regret"`, `update="saddle"`).

- [ ] **Step 5: Commit**

```bash
git add experiments/paper1/configs.py tests/test_paper1_reshaping_configs.py
git commit -m "feat(paper1): reshaping_on/off saddle ablation configs (phi_lr 1e-3 vs 0)"
```

---

### Task 3: Eval sources the exact training arch (`--loaded-config`)

**Files:**
- Modify: `experiments/tabarena/run.py`

**Interfaces:**
- Consumes: `experiments.paper1.configs.CONFIGS[name].model_cfg`, `LoadedCheckpointPredictor(model_cfg, ckpt_path, device)`.
- Produces: `run.py` flag `--loaded-config <name>`; when set with `--loaded-checkpoint`, the predictor is built from `CONFIGS[name].model_cfg` (exact arch: lora_rank, pretrained, monotone_head, num_quantiles).

- [ ] **Step 1: Add the flag and use the config's model_cfg**

In `experiments/tabarena/run.py`, add next to `--loaded-checkpoint`:

```python
    p.add_argument(
        "--loaded-config",
        default=None,
        help="paper1 config name whose model_cfg built the --loaded-checkpoint. "
        "Guarantees the eval arch matches training (lora_rank, pretrained, head).",
    )
```

Replace the `--loaded-checkpoint` branch's hardcoded `model_cfg` with:

```python
        if args.loaded_checkpoint is not None:
            from tabzz.eval.tabarena import LoadedCheckpointPredictor

            if args.loaded_config is not None:
                from experiments.paper1.configs import CONFIGS

                model_cfg = CONFIGS[args.loaded_config].model_cfg
            else:
                # Fallback: the post-training arch (grouped pretrained + LoRA-16).
                model_cfg = ModelConfig(
                    task="regression", num_quantiles=args.num_quantiles,
                    lora_rank=16, pretrained=True,
                )
            predictor = LoadedCheckpointPredictor(
                model_cfg, args.loaded_checkpoint, device=args.device
            )
```

- [ ] **Step 2: Smoke the wiring (arch match, no network)**

Run:
```bash
conda run -n tabzz python -c "from experiments.paper1.configs import CONFIGS; c=CONFIGS['reshaping_on'].model_cfg; print('lora', c.lora_rank, 'pretrained', c.pretrained, 'mono', c.monotone_head, 'nq', c.num_quantiles)"
```
Expected: `lora 0 pretrained False mono True nq 999` — the from-scratch reshaping arch.

- [ ] **Step 3: Commit**

```bash
git add experiments/tabarena/run.py
git commit -m "feat(eval): --loaded-config sources exact training model_cfg for --loaded-checkpoint"
```

---

### Task 4: Local end-to-end smoke (φ moves on `on`, frozen on `off`)

**Files:**
- Create: `experiments/local/reshaping_smoke.py`

**Interfaces:**
- Consumes: `experiments.paper1.run_experiment` (subprocess), `experiments.paper1.configs.CONFIGS`, `LoadedCheckpointPredictor`, tabarena loader/pipeline.
- Produces: prints per-arm final `kl_phi`; asserts `reshaping_on_tiny` moves φ (`kl_phi` grows > a threshold) while `reshaping_off_tiny` stays ~0; and that train→save→load→forward runs.

- [ ] **Step 1: Write the smoke**

```python
# experiments/local/reshaping_smoke.py
"""Local wire-check for the reshaping ablation.

Trains reshaping_on_tiny (phi live) and reshaping_off_tiny (phi frozen) on CPU,
parses the final kl_phi from each run, and asserts phi moves only when on. Then
loads each saved checkpoint and runs one forward via LoadedCheckpointPredictor.
Requires the GBDT reference (catboost or the HistGBR fallback) for reward=regret.
"""

import re
import subprocess
import sys
from pathlib import Path

import numpy as np

CKPT = Path("runs/paper1/checkpoints")
PY = sys.executable


def _train(name: str, out: Path) -> float:
    r = subprocess.run(
        [PY, "-m", "experiments.paper1.run_experiment", name, "--device", "cpu", "--out", str(out)],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        raise SystemExit(f"{name} failed:\n{r.stderr[-2000:]}")
    kls = re.findall(r"kl[_ ]?phi[=:]?\s*([0-9.]+)", r.stdout + r.stderr, re.I)
    return float(kls[-1]) if kls else 0.0


def _forward(name: str, ckpt: Path) -> None:
    from experiments.paper1.configs import CONFIGS
    from tabzz.eval.tabarena import (LoadedCheckpointPredictor, batch_from_split,
                                     build_partition, default_source, preprocess_split)

    cfg = CONFIGS[name].model_cfg
    pred = LoadedCheckpointPredictor(cfg, str(ckpt), device="cpu")
    src = default_source()
    held = build_partition([s.task_id for s in src.list_regression_tasks()],
                           held_out_frac=0.4, seed=0)["held_out"]
    data = src.load_task(held[0])
    idx = np.random.default_rng(0).permutation(data.X.shape[0])[:200]
    tr, te = np.sort(idx[:150]), np.sort(idx[150:])
    X, y, _ = preprocess_split(data.X, data.y, data.categorical_mask, tr)
    q = pred.predict(X, y, split=None, test_batch=batch_from_split(X, y, tr, te, device="cpu"))
    assert np.isfinite(q).all(), f"{name}: non-finite quantiles"


def main() -> None:
    CKPT.mkdir(parents=True, exist_ok=True)
    kl = {}
    for name in ("reshaping_on_tiny", "reshaping_off_tiny"):
        out = CKPT / f"{name}.pt"
        kl[name] = _train(name, out)
        _forward(name, out)
        print(f"  {name}: final kl_phi = {kl[name]:.4f}")
    assert kl["reshaping_off_tiny"] < 1e-4, "phi moved with phi_lr=0 (control broken)"
    assert kl["reshaping_on_tiny"] > kl["reshaping_off_tiny"], "phi did not move when on"
    print("SMOKE OK: phi moves on `on`, frozen on `off`; train->save->load->forward runs")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the smoke**

Run: `conda run -n tabzz python -m experiments.local.reshaping_smoke`
Expected: both arms train + forward; ends `SMOKE OK`, with `reshaping_on_tiny` kl_phi > 0 and `reshaping_off_tiny` kl_phi ≈ 0. (If `kl_phi` is ~0 for *both*, the Task-1 fix did not let φ escape the clamps — investigate `clamp_phi` ranges before scaling up, per the spec's risk note.)

- [ ] **Step 3: Commit**

```bash
git add experiments/local/reshaping_smoke.py
git commit -m "test(local): reshaping ablation smoke (phi moves on/off + save/load/forward)"
```

---

### Task 5: Kaggle real pair + held-out comparison

**Files:**
- Create: `experiments/local/compare_reshaping.py`
- (LOCAL-ONLY, under git-excluded `kaggle/`) reuse `kaggle/push_run.py`

**Interfaces:**
- Consumes: `kaggle/push_run.py`, `CONFIGS["reshaping_on"|"reshaping_off"]`, `run.py --loaded-checkpoint --loaded-config`.
- Produces: two checkpoints trained on Kaggle T4, held-out CSVs pulled to `kaggle/output/heldout_reshaping_{on,off}.csv`, and a printed paired verdict.

- [ ] **Step 1: Train each arm on Kaggle (serial, one slug at a time)**

For `<ARM>` in `reshaping_on`, `reshaping_off`:

```
conda run --no-capture-output -n tabzz python kaggle/push_run.py \
  --branch feat/reshaping-fidelity --slug tabzz-train-<ARM> \
  --command "pip install -q openml catboost && OPENML_SKIP_PARQUET=false \
python -m experiments.paper1.run_experiment <ARM> --seed 0 --device cuda \
  --out /kaggle/working/ckpt_<ARM>.pt"
```

(No `--dataset` needed — reshaping trains from scratch on the synthetic prior; the GBDT reference needs `catboost`. `--no-catboost` is NOT passed here.) Pull each `ckpt_<ARM>.pt` locally, bundle both into a private dataset `killerzax1/tabzz-reshaping-ckpts` (see the kaggle-tabpfn-weights-dataset memory for the Windows CLI upload workaround), and confirm `kaggle datasets status` is `ready`.

- [ ] **Step 2: Held-out eval per arm** (mount the checkpoints dataset; `--loaded-config` fixes the arch)

For `<ARM>` in `reshaping_on`, `reshaping_off`:

```
conda run --no-capture-output -n tabzz python kaggle/push_run.py \
  --branch feat/reshaping-fidelity --slug tabzz-eval-<ARM> \
  --dataset killerzax1/tabzz-reshaping-ckpts \
  --command "pip install -q openml datasets && OPENML_SKIP_PARQUET=false \
python -m experiments.tabarena.run --pool held_out --allow-held-out --mode in_context \
  --benchmark beyondarena --split-types random --reward crps --device cuda \
  --splits-per-task 3 --num-quantiles 999 --max-instances 10000 \
  --loaded-config <ARM> \
  --loaded-checkpoint /kaggle/input/datasets/killerzax1/tabzz-reshaping-ckpts/ckpt_<ARM>.pt \
  --out /kaggle/working/heldout_reshaping_<ARM>.csv"
```

Pull both `heldout_reshaping_<ARM>.csv` to `kaggle/output/`.

- [ ] **Step 3: Comparison script**

```python
# experiments/local/compare_reshaping.py
"""Paired reshaping_on vs reshaping_off held-out CRPS verdict.

Negative mean diff (on - off) beyond ~2*SE = reshaping helped.
"""

from pathlib import Path

import numpy as np
import pandas as pd


def _load(tag: str) -> pd.DataFrame:
    return pd.read_csv(Path("kaggle/output") / f"heldout_reshaping_{tag}.csv")


def main() -> None:
    on, off = _load("on"), _load("off")
    m = on.merge(off, on=["task_id", "repeat", "fold"], suffixes=("_on", "_off"))
    d = m["crps_on"].to_numpy() - m["crps_off"].to_numpy()
    n = len(d)
    se = float(np.std(d, ddof=1) / n**0.5) if n > 1 else float("nan")
    print(f"on mean CRPS  = {on['crps'].mean():.4f}")
    print(f"off mean CRPS = {off['crps'].mean():.4f}")
    print(f"[verdict] on - off = {d.mean():+.4f} +/- {se:.4f} (n={n})  "
          f"-> {'reshaping HELPED' if d.mean() < -2 * se else 'null/no help'}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the comparison**

Run: `conda run -n tabzz python -m experiments.local.compare_reshaping`
Expected: prints the two means and the paired `on - off` diff ± SE. Verdict: negative beyond ~2·SE ⇒ reshaping helped; otherwise null.

- [ ] **Step 5: Record the result + commit the analysis script**

Append the numbers to `experiments/paper1/RESULTS.md` (a new "Stage — φ-reshaping ablation" section: the φ-moves diagnostic from the smoke/full runs, and the held-out `on` vs `off` verdict). Then:

```bash
git add experiments/local/compare_reshaping.py experiments/paper1/RESULTS.md
git commit -m "feat(analysis): reshaping on/off held-out comparison + result writeup"
```

---

## Self-Review

**Spec coverage:**
- Audit item 1 (KL coeff = 1/β) → Task 1 (`_guard_penalty` uses `kl_scale/effective_beta`) + scaling test. ✓
- Audit item 2 (score /N) → Task 1 (`.sum()`→`.mean()`) + batch-invariance test. ✓
- Branch strategy (off `tabpfn-reference`; delete stale) → Task 0. ✓
- Ablation configs (on/off, `phi_lr` 1e-3 vs 0) → Task 2. ✓
- Eval arch-match wrinkle (from-scratch, not hardcoded pretrained=True/lora16) → Task 3 (`--loaded-config`). ✓
- Diagnostics (φ moves: kl_phi) → Task 4 smoke asserts it; the full runs print it. ✓
- Real held-out verdict (paired on vs off) → Task 5. ✓
- Compute: local smoke then Kaggle T4 → Tasks 4, 5. ✓

**Placeholder scan:** no TBD/TODO; every code step shows complete code; commands have expected output.

**Type consistency:** `_guard_penalty(phi, phi_0, guard_cfg, effective_beta) -> (Tensor, Tensor)` used identically in the test and in `step()`; `LearnableHPConfig.kl_scale` used in both; `reinforce_grad` unchanged (per-sample `(B,)`), reduced by `.mean()` in the consumer; `--loaded-config` sources `CONFIGS[name].model_cfg` consumed by `LoadedCheckpointPredictor(model_cfg, ...)`.

**Known follow-ups (out of scope):** audit items 3–6 (latent-KL wording, reparam de-bias, `enum`, stale TODO); the D2 head/loss axis; `reward="oracle"` variant; full from-scratch pretraining at scale.
