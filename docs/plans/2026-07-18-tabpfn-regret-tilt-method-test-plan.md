# TabPFN-Regret Tilt Method Test — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Answer "does TabPFN-regret tilting improve TabICL?" by post-training TabICL with the tilt vs an identical-compute uniform control on real data, then comparing on the held-out pool.

**Architecture:** Add one `Prior` implementation (`RealDataPrior`) that streams dev-pool datasets as `SyntheticBatch`es, so the existing `TiltedPrior` + `RoundBasedScheme` LoRA post-training runs unchanged. Add a checkpoint save to `run_experiment.py` and a `LoadedCheckpointPredictor` so post-trained checkpoints are scored by the existing `tabarena` runner. Smoke locally on `ModelConfig.tiny()`, then run the 5-checkpoint matrix on Kaggle T4.

**Tech Stack:** Python 3.13, PyTorch, existing tabzz interfaces (`Prior`, `SyntheticBatch`, `TabICLModel`, `RoundBasedScheme`, `TiltedPrior`, `make_baseline`), the `tabarena` eval package, `kaggle/push_run.py`.

## Global Constraints

- Python 3.13; modern type syntax (`X | Y`, `list[X]`); **never** `from __future__ import annotations`.
- Google-style docstrings (Args/Returns/Raises, 4-space indent). Comments only where the WHY is non-obvious.
- `Loss.__call__` returns unreduced `(B,)`; reduction stays in the caller.
- Only `src/tabzz/adapters/` may `import tabicl`.
- `SyntheticBatch.train_sizes` split uses `train_sizes.min()`.
- `TabICLModel` is **not** an `nn.Module`; its `nn.Module` is `model.module`. Use `model.module.state_dict()` / `model.trainable_parameters()`.
- `col_feature_group=False` in `TabICLModel` — required for the per-dataset active-feature `d` tensor.
- `TiltedPrior.sample` toggles `self.model.module.training` (not `self.model.training`).
- Tests: fast unit tests mock/avoid the heavy TabICL forward; heavyweight tests get `@pytest.mark.slow` (deselected by default). Run `conda run -n tabzz python -m pytest tests/ -q`.
- Never commit `kaggle/**` (git-excluded) or `.docs/**` (git-ignored); TabPFN weights ride the private Kaggle dataset `killerzax1/tabpfn-v3-weights`, never a token in a command.

---

### Task 1: `RealDataPrior` — stream dev-pool datasets as `SyntheticBatch`

**Files:**
- Create: `src/tabzz/priors/real_data_prior.py`
- Test: `tests/test_real_data_prior.py`

**Interfaces:**
- Consumes: `tabzz.interfaces.prior.Prior`, `tabzz.interfaces.dataset.SyntheticBatch`, `tabzz.eval.tabarena.loader` (`TabArenaSource` protocol: `list_regression_tasks`, `load_task`, `load_splits`), `tabzz.eval.tabarena.pipeline.preprocess_split`.
- Produces: `RealDataPrior(source, task_ids, *, total_rows=256, train_frac=0.7, device="cpu")` with `sample(batch_size, *, generator) -> SyntheticBatch` (task="regression"). All datasets in a batch share `T = total_rows`; features are zero-padded to the batch-max `H` with per-dataset `d`.

- [ ] **Step 1: Write the failing test** (uses a fake source — no network, no TabICL)

```python
# tests/test_real_data_prior.py
import numpy as np
import torch

from tabzz.eval.tabarena.loader import TaskData, TaskSpec
from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.priors.real_data_prior import RealDataPrior


class _FakeSource:
    """Two synthetic regression tasks with different feature counts."""

    def __init__(self):
        rng = np.random.default_rng(0)
        self._data = {
            10: TaskData(10, rng.normal(size=(400, 3)).astype("float32"),
                         rng.normal(size=400).astype("float32"), np.zeros(3, bool)),
            11: TaskData(11, rng.normal(size=(400, 5)).astype("float32"),
                         rng.normal(size=400).astype("float32"), np.zeros(5, bool)),
        }

    def list_regression_tasks(self):
        return [TaskSpec(task_id=t, name=str(t), n_rows=400, n_features=d.X.shape[1])
                for t, d in self._data.items()]

    def load_task(self, task_id):
        return self._data[task_id]


def test_sample_shapes_and_padding():
    prior = RealDataPrior(_FakeSource(), task_ids=[10, 11], total_rows=64, train_frac=0.75)
    g = torch.Generator().manual_seed(0)
    batch = prior.sample(4, generator=g)
    assert isinstance(batch, SyntheticBatch)
    assert batch.task == "regression"
    assert batch.X.shape == (4, 64, 5)          # H padded to max feature count
    assert batch.y.shape == (4, 64)
    assert batch.seq_lens.tolist() == [64, 64, 64, 64]
    assert batch.train_sizes.tolist() == [48, 48, 48, 48]   # round(64 * 0.75)
    assert set(batch.d.tolist()) <= {3, 5}      # per-dataset active feature count
    # padded feature columns beyond d[i] are exactly zero
    for i in range(4):
        di = int(batch.d[i].item())
        assert torch.count_nonzero(batch.X[i, :, di:]) == 0


def test_sample_is_deterministic_given_generator():
    prior = RealDataPrior(_FakeSource(), task_ids=[10, 11], total_rows=64)
    b1 = prior.sample(4, generator=torch.Generator().manual_seed(7))
    b2 = prior.sample(4, generator=torch.Generator().manual_seed(7))
    assert torch.equal(b1.X, b2.X) and torch.equal(b1.d, b2.d)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `conda run -n tabzz python -m pytest tests/test_real_data_prior.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'tabzz.priors.real_data_prior'`.

- [ ] **Step 3: Write the implementation**

```python
# src/tabzz/priors/real_data_prior.py
"""Prior that streams real regression datasets as SyntheticBatches.

Lets the D1 tilt / RoundBasedScheme post-train on real data (the dev task pool)
instead of the synthetic TabICL prior. Satisfies the Prior seam, so TiltedPrior
and the training schemes consume it unchanged. Each batch fixes a common row
count T (datasets with fewer rows are skipped) and zero-pads features to the
batch-max width H, emitting the per-dataset active-feature count d — the layout
TabICLModel expects (col_feature_group=False).
"""

import numpy as np
import torch

from tabzz.eval.tabarena.pipeline import preprocess_split
from tabzz.interfaces.dataset import SyntheticBatch
from tabzz.interfaces.prior import Prior


class RealDataPrior(Prior):
    """Sample real datasets from a task pool as regression SyntheticBatches.

    Args:
        source: A TabArenaSource (list_regression_tasks / load_task).
        task_ids: Task ids to draw from (the dev pool — never held-out).
        total_rows: Rows per dataset in the batch (T); datasets with fewer usable
            rows are skipped when drawn.
        train_frac: Fraction of the T rows used as in-context train rows.
        device: Torch device string.
        min_rows: Minimum raw rows a task must have to be eligible.
    """

    def __init__(
        self,
        source,
        task_ids: list[int],
        *,
        total_rows: int = 256,
        train_frac: float = 0.7,
        device: str = "cpu",
        min_rows: int = 32,
    ) -> None:
        self.source = source
        self.task_ids = list(task_ids)
        self.total_rows = total_rows
        self.train_frac = train_frac
        self.device = device
        self.min_rows = max(min_rows, total_rows)
        self._cache: dict[int, object] = {}

    def _load(self, task_id: int):
        if task_id not in self._cache:
            self._cache[task_id] = self.source.load_task(task_id)
        return self._cache[task_id]

    def _one(self, task_id: int, generator: torch.Generator) -> tuple[np.ndarray, np.ndarray, int]:
        """Return (X_num[T, d], y_std[T], d) for one drawn dataset."""
        data = self._load(task_id)
        n = data.X.shape[0]
        perm = torch.randperm(n, generator=generator).numpy()[: self.total_rows]
        n_train = max(2, int(round(self.total_rows * self.train_frac)))
        train_idx = perm[:n_train]
        X_num, y_std, _ = preprocess_split(data.X, data.y, data.categorical_mask, train_idx)
        return X_num[perm], y_std[perm], X_num.shape[1]

    def sample(self, batch_size: int, *, generator: torch.Generator) -> SyntheticBatch:
        """Sample a batch of real datasets (see class docstring)."""
        eligible = [
            t for t in self.task_ids if self._load(t).X.shape[0] >= self.min_rows
        ]
        if not eligible:
            raise ValueError("No eligible tasks meet min_rows for RealDataPrior.")
        pick = [
            eligible[int(torch.randint(len(eligible), (1,), generator=generator).item())]
            for _ in range(batch_size)
        ]
        rows = [self._one(t, generator) for t in pick]
        H = max(d for _, _, d in rows)
        T = self.total_rows
        n_train = max(2, int(round(T * self.train_frac)))
        X = torch.zeros((batch_size, T, H), dtype=torch.float32, device=self.device)
        y = torch.zeros((batch_size, T), dtype=torch.float32, device=self.device)
        d = torch.zeros(batch_size, dtype=torch.long, device=self.device)
        for i, (xi, yi, di) in enumerate(rows):
            X[i, :, :di] = torch.as_tensor(xi, dtype=torch.float32, device=self.device)
            y[i] = torch.as_tensor(yi, dtype=torch.float32, device=self.device)
            d[i] = di
        return SyntheticBatch(
            X=X,
            y=y,
            d=d,
            seq_lens=torch.full((batch_size,), T, dtype=torch.long, device=self.device),
            train_sizes=torch.full((batch_size,), n_train, dtype=torch.long, device=self.device),
            task="regression",
        )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `conda run -n tabzz python -m pytest tests/test_real_data_prior.py -q`
Expected: PASS (2 passed).

- [ ] **Step 5: Commit**

```bash
git add src/tabzz/priors/real_data_prior.py tests/test_real_data_prior.py
git commit -m "feat(priors): RealDataPrior — stream real datasets as SyntheticBatches"
```

---

### Task 2: Save the post-trained checkpoint in `run_experiment.py`

**Files:**
- Modify: `experiments/paper1/run_experiment.py` (add `--out`, save after training, real-prior branch)
- Test: `tests/test_run_experiment_checkpoint.py`

**Interfaces:**
- Consumes: `tabzz.utils.checkpoint.save_checkpoint(model, optimizer, epoch, loss, path)`, `RealDataPrior` (Task 1).
- Produces: after a run, a checkpoint file at `--out` containing `{"model_state_dict", "optimizer_state_dict", "epoch", "loss"}` where `model_state_dict` is `model.module.state_dict()`.

- [ ] **Step 1: Add the real-prior branch to `_make_prior`**

In `experiments/paper1/run_experiment.py`, replace the body of `_make_prior` so `cfg.prior == "real"` builds a `RealDataPrior` over the dev pool:

```python
def _make_prior(cfg, device: str):
    """Construct the base prior from the experiment config.

    Args:
        cfg: ExperimentConfig.
        device: Torch device string.

    Returns:
        A Prior instance (RealDataPrior, LearnableHPPrior, or TabICLPrior).
    """
    if cfg.prior == "real":
        from tabzz.eval.tabarena import build_partition, default_source
        from tabzz.priors.real_data_prior import RealDataPrior

        source = default_source()
        specs = source.list_regression_tasks()
        dev_ids = build_partition([s.task_id for s in specs], held_out_frac=0.4, seed=0)["dev"]
        return RealDataPrior(
            source,
            dev_ids,
            total_rows=cfg.prior_cfg.max_seq_len,
            train_frac=0.7,
            device=device,
        )

    from tabzz.adapters.tabicl_prior import TabICLPrior

    if cfg.prior == "learnable":
        from tabzz.priors.learnable_hp_prior import LearnableHPPrior

        return LearnableHPPrior(cfg=cfg.learnable_hp_cfg, prior_cfg=cfg.prior_cfg, device=device)
    return TabICLPrior(cfg.prior_cfg, device=device)
```

- [ ] **Step 2: Add `--out` and save both schemes' result**

Add the argument in `main()` (next to `--device`):

```python
    parser.add_argument(
        "--out",
        default=None,
        help="Path to write the post-trained checkpoint (model+optimizer state).",
    )
```

Make `_run_round` / `_run_saddle` return their `optimizer` and final `loss`, and after the dispatch in `main()` save when `--out` is set:

```python
    if cfg.update == "saddle":
        optimizer, last_loss = _run_saddle(cfg, model, prior, loss_fn, baseline, device, seed)
    elif cfg.update == "round":
        optimizer, last_loss = _run_round(cfg, model, prior, loss_fn, baseline, device, seed)
    else:
        print(f"Unknown update scheme: {cfg.update}", file=sys.stderr)
        sys.exit(1)

    if args.out is not None:
        from pathlib import Path

        from tabzz.utils.checkpoint import save_checkpoint

        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        save_checkpoint(model.module, optimizer, epoch=0, loss=float(last_loss), path=args.out)
        print(f"Saved checkpoint to {args.out}")
```

Update `_run_round` to `return optimizer, metrics["loss"]` on its last line, and `_run_saddle` likewise (`return optimizer, metrics["loss"]`), where `metrics` is the last loop value.

- [ ] **Step 3: Write the failing smoke test** (tiny, CPU, real-forward → mark slow)

```python
# tests/test_run_experiment_checkpoint.py
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.slow
def test_uniform_control_tiny_saves_loadable_checkpoint(tmp_path):
    out = tmp_path / "ckpt.pt"
    r = subprocess.run(
        [sys.executable, "-m", "experiments.paper1.run_experiment",
         "uniform_control_tiny", "--device", "cpu", "--out", str(out)],
        capture_output=True, text=True,
    )
    assert r.returncode == 0, r.stderr
    assert out.exists()
    import torch
    ckpt = torch.load(out, map_location="cpu", weights_only=True)
    assert "model_state_dict" in ckpt and "optimizer_state_dict" in ckpt
```

- [ ] **Step 4: Run the test**

Run: `conda run -n tabzz python -m pytest tests/test_run_experiment_checkpoint.py -m slow -q`
Expected: PASS (uses the existing `uniform_control_tiny` config, which trains a tiny CPU model and now saves).

- [ ] **Step 5: Commit**

```bash
git add experiments/paper1/run_experiment.py tests/test_run_experiment_checkpoint.py
git commit -m "feat(paper1): save post-trained checkpoint (--out) + real-data prior branch"
```

---

### Task 3: TabPFN + real-data configs in `paper1/configs.py`

**Files:**
- Modify: `experiments/paper1/configs.py`
- Test: `tests/test_paper1_tabpfn_configs.py`

**Interfaces:**
- Consumes: existing `_make_headline`, `_FULL_SPECS`, `CONFIGS`.
- Produces: config names `tabpfn_synth_tilt`, `tabpfn_synth_uniform`, `tabpfn_real_tilt`, `tabpfn_real_uniform` (+ `_tiny` variants) with `reward="regret_tabpfn"`, `update="round"`, `loss="crps"`; the `real_*` ones use `prior="real"`; the `*_uniform` ones set `round_cfg.beta=0`.

- [ ] **Step 1: Allow `prior="real"` through `_make_headline`**

`_make_headline` already forwards `prior` into `ExperimentConfig`; no change needed there. `learnable_hp_cfg` stays `None` for `prior in {"tabicl", "real"}` (the existing `== "learnable"` check already handles this).

- [ ] **Step 2: Add the four specs** to `_FULL_SPECS` (append inside the list, before the closing `]`):

```python
    # -----------------------------------------------------------------
    # TabPFN-regret method test — tilt vs uniform on synthetic vs real
    # -----------------------------------------------------------------
    dict(name="tabpfn_synth_tilt", prior="tabicl", reward="regret_tabpfn",
         loss="crps", update="round", anchor=0.0, seeds=[0, 1, 2]),
    dict(name="tabpfn_synth_uniform", prior="tabicl", reward="regret_tabpfn",
         loss="crps", update="round", anchor=0.0, seeds=[0, 1, 2]),
    dict(name="tabpfn_real_tilt", prior="real", reward="regret_tabpfn",
         loss="crps", update="round", anchor=0.0, seeds=[0, 1, 2]),
    dict(name="tabpfn_real_uniform", prior="real", reward="regret_tabpfn",
         loss="crps", update="round", anchor=0.0, seeds=[0, 1, 2]),
```

The `*_uniform` β=0 behavior is automatic: `_make_headline` sets `beta = 0.0 if "uniform_control" in base_name else 1.0`. Extend that check to also match `_uniform`:

Change (in `_make_headline`, the round branch):

```python
        beta = 0.0 if ("uniform_control" in base_name or base_name.endswith("_uniform")) else 1.0
```

- [ ] **Step 3: Write the failing test**

```python
# tests/test_paper1_tabpfn_configs.py
import pytest

from experiments.paper1.configs import CONFIGS


@pytest.mark.parametrize("name", [
    "tabpfn_synth_tilt", "tabpfn_synth_uniform",
    "tabpfn_real_tilt", "tabpfn_real_uniform",
])
def test_tabpfn_configs_exist(name):
    cfg = CONFIGS[name]
    assert cfg.reward == "regret_tabpfn"
    assert cfg.update == "round"
    assert CONFIGS[f"{name}_tiny"] is not None


def test_uniform_beta_zero_tilt_beta_one():
    assert CONFIGS["tabpfn_real_uniform"].round_cfg.beta == 0.0
    assert CONFIGS["tabpfn_real_tilt"].round_cfg.beta == 1.0


def test_real_prior_field():
    assert CONFIGS["tabpfn_real_tilt"].prior == "real"
    assert CONFIGS["tabpfn_synth_tilt"].prior == "tabicl"
```

- [ ] **Step 4: Run the test**

Run: `conda run -n tabzz python -m pytest tests/test_paper1_tabpfn_configs.py -q`
Expected: PASS (7 passed).

- [ ] **Step 5: Commit**

```bash
git add experiments/paper1/configs.py tests/test_paper1_tabpfn_configs.py
git commit -m "feat(paper1): tabpfn-regret tilt/uniform configs (synthetic + real prior)"
```

---

### Task 4: `LoadedCheckpointPredictor` + eval wiring for post-trained checkpoints

**Files:**
- Modify: `src/tabzz/eval/tabarena/pipeline.py` (add `LoadedCheckpointPredictor`)
- Modify: `src/tabzz/eval/tabarena/__init__.py` (export it)
- Modify: `experiments/tabarena/run.py` (add `--loaded-checkpoint`)
- Test: `tests/test_loaded_checkpoint_predictor.py`

**Interfaces:**
- Consumes: `TabICLModel(model_cfg, device)`, `model.module.load_state_dict`, `model.forward_train(batch) -> (1, n_test, m)`, the `Predictor` protocol.
- Produces: `LoadedCheckpointPredictor(model_cfg, ckpt_path, device="cpu")` with `.predict(X_num, y_std, split, test_batch) -> np.ndarray (n_test, m)`. `run.py` gains `--loaded-checkpoint PATH`; when set, the in-context predictor is this instead of `InContextPredictor(RealTabICLRegressor)`.

- [ ] **Step 1: Write the failing test** (mock the model — no real TabICL)

```python
# tests/test_loaded_checkpoint_predictor.py
import numpy as np
import torch

from tabzz.config.base import ModelConfig
from tabzz.eval.tabarena.loader import Split
from tabzz.eval.tabarena.pipeline import LoadedCheckpointPredictor, batch_from_split


def test_loaded_checkpoint_predictor_predicts(monkeypatch, tmp_path):
    cfg = ModelConfig.tiny()
    cfg.task = "regression"

    # Build a tiny model, save its module state, then load it back through the predictor.
    from tabzz.adapters.tabicl_model import TabICLModel
    model = TabICLModel(cfg, device="cpu")
    ckpt = tmp_path / "m.pt"
    torch.save({"model_state_dict": model.module.state_dict(),
                "optimizer_state_dict": {}, "epoch": 0, "loss": 0.0}, ckpt)

    pred = LoadedCheckpointPredictor(cfg, str(ckpt), device="cpu")
    X = np.random.default_rng(0).normal(size=(40, cfg_feature_dim := 4)).astype("float32")
    y = np.random.default_rng(1).normal(size=40).astype("float32")
    split = Split(repeat=0, fold=0, train_idx=np.arange(30), val_idx=np.array([], int),
                  test_idx=np.arange(30, 40), split_type="iid")
    tb = batch_from_split(X, y, split.train_idx, split.test_idx, device="cpu")
    q = pred.predict(X, y, split, tb)
    assert q.shape == (10, cfg.num_quantiles)
    assert np.isfinite(q).all()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `conda run -n tabzz python -m pytest tests/test_loaded_checkpoint_predictor.py -q`
Expected: FAIL — `ImportError: cannot import name 'LoadedCheckpointPredictor'`.

- [ ] **Step 3: Implement the predictor** (append to `pipeline.py`)

```python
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
        from dataclasses import replace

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
            q = self.model.forward_train(test_batch)  # (1, n_test, m)
        return q[0].detach().cpu().numpy()
```

Export it in `src/tabzz/eval/tabarena/__init__.py` (add to the imports from `.pipeline` and to `__all__`).

- [ ] **Step 4: Run test to verify it passes**

Run: `conda run -n tabzz python -m pytest tests/test_loaded_checkpoint_predictor.py -q`
Expected: PASS.

- [ ] **Step 5: Wire `--loaded-checkpoint` into `experiments/tabarena/run.py`**

Add the argument next to `--checkpoint`:

```python
    p.add_argument(
        "--loaded-checkpoint",
        default=None,
        help="Path to a post-trained checkpoint (save_checkpoint format). Scored "
        "via LoadedCheckpointPredictor with the paper1 full model_cfg (lora_rank=16).",
    )
```

In the `in_context` branch of `main()`, choose the predictor:

```python
    if args.mode == "in_context":
        if args.loaded_checkpoint is not None:
            from dataclasses import replace

            from tabzz.eval.tabarena import LoadedCheckpointPredictor

            model_cfg = ModelConfig(task="regression", num_quantiles=args.num_quantiles, lora_rank=16)
            predictor = LoadedCheckpointPredictor(model_cfg, args.loaded_checkpoint, device=args.device)
        else:
            from tabzz.adapters.tabicl_regressor import RealTabICLRegressor

            reg_kwargs = {"model_path": args.checkpoint} if args.checkpoint else {}
            regressor = RealTabICLRegressor(
                device=args.device, n_estimators=args.n_estimators,
                num_quantiles=args.num_quantiles, **reg_kwargs,
            )
            predictor = InContextPredictor(regressor, max_context=args.max_context)
```

- [ ] **Step 6: Commit**

```bash
git add src/tabzz/eval/tabarena/pipeline.py src/tabzz/eval/tabarena/__init__.py experiments/tabarena/run.py tests/test_loaded_checkpoint_predictor.py
git commit -m "feat(eval): LoadedCheckpointPredictor + --loaded-checkpoint for post-trained models"
```

---

### Task 5: Local end-to-end smoke (tiny, CPU/GPU)

**Files:**
- Create: `experiments/local/tabpfn_tilt_smoke.py` (orchestration + assertions)

**Interfaces:**
- Consumes: `experiments.paper1.run_experiment` (via subprocess), `experiments.tabarena.run` (via subprocess). No new library code.
- Produces: proof that train→save→load→eval runs for both a tilt and a uniform tiny config, and prints the two held-out CRPS numbers.

- [ ] **Step 1: Write the smoke script**

```python
# experiments/local/tabpfn_tilt_smoke.py
"""Local wire-check: train tiny tilt + uniform on real data, save, load, eval.

Not a credible result — proves RealDataPrior -> TiltedPrior -> RoundBasedScheme
-> save_checkpoint -> LoadedCheckpointPredictor -> held-out eval runs end to end.
Requires the local TabPFN weights cache (see kaggle-tabpfn-weights-dataset memory)
so the regret_tabpfn reference loads.
"""

import subprocess
import sys
from pathlib import Path

CKPT_DIR = Path("runs/paper1/checkpoints")
PY = sys.executable


def _run(args: list[str]) -> None:
    print("+", " ".join(args), flush=True)
    r = subprocess.run(args, text=True)
    if r.returncode != 0:
        raise SystemExit(f"command failed: {' '.join(args)}")


def main() -> None:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("tabpfn_real_tilt_tiny", "tabpfn_real_uniform_tiny"):
        out = CKPT_DIR / f"{name}.pt"
        _run([PY, "-m", "experiments.paper1.run_experiment", name,
              "--device", "cpu", "--out", str(out)])
        _run([PY, "-m", "experiments.tabarena.run",
              "--pool", "held_out", "--allow-held-out", "--mode", "in_context",
              "--benchmark", "beyondarena", "--split-types", "random",
              "--reward", "tabpfn", "--device", "cpu",
              "--max-tasks", "2", "--splits-per-task", "1", "--num-quantiles", "99",
              "--max-instances", "3000", "--loaded-checkpoint", str(out),
              "--out", f"runs/tabarena/smoke_{name}.csv"])
    print("SMOKE OK")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the smoke** (needs the local TabPFN weights cache present)

Run: `conda run -n tabzz python -m experiments.local.tabpfn_tilt_smoke`
Expected: both configs train (a few rounds), save a checkpoint, and the eval prints a held-out summary for each. Ends with `SMOKE OK`. This is a wire-check; the two CRPS numbers are not meaningful at tiny scale.

- [ ] **Step 3: Commit**

```bash
git add experiments/local/tabpfn_tilt_smoke.py
git commit -m "test(local): end-to-end tabpfn-tilt smoke (train->save->load->eval)"
```

---

### Task 6: Kaggle 5-checkpoint run + comparison

**Files:**
- Create: `kaggle/run_tabpfn_tilt.sh` (LOCAL-ONLY, never committed — under git-excluded `kaggle/`)
- Create: `experiments/local/compare_tilt_uniform.py` (analysis of the pulled CSVs)

**Interfaces:**
- Consumes: `kaggle/push_run.py --dataset killerzax1/tabpfn-v3-weights`, the four `tabpfn_*` configs, `--loaded-checkpoint` eval. TabPFN weights mounted at `/kaggle/input/datasets/killerzax1/tabpfn-v3-weights/` and copied to a writable dir (see the kaggle-tabpfn-weights-dataset memory).
- Produces: 4 checkpoints trained on Kaggle + 5 held-out eval CSVs (baseline + 4) pulled to `kaggle/output/`; a printed A/B verdict.

- [ ] **Step 1: Training command per config** (one Kaggle kernel per config; run serially to avoid GPU-quota bursts). Each kernel trains and writes the checkpoint into `/kaggle/working` so it is returned by `kernels_output`:

```
conda run --no-capture-output -n tabzz python kaggle/push_run.py \
  --branch tabpfn-reference --slug tabzz-train-<CONFIG> --no-catboost \
  --dataset killerzax1/tabpfn-v3-weights \
  --command "pip install -q tabpfn openml datasets && mkdir -p /kaggle/working/tpfn && \
cp /kaggle/input/datasets/killerzax1/tabpfn-v3-weights/tabpfn-v3-regressor-v3_default.ckpt /kaggle/working/tpfn/ && \
OPENML_SKIP_PARQUET=false TABPFN_MODEL_CACHE_DIR=/kaggle/working/tpfn TABPFN_MAX_BATCHED_TEST_ROWS=4096 \
python -m experiments.paper1.run_experiment <CONFIG> --seed 0 --device cuda \
  --out /kaggle/working/ckpt_<CONFIG>.pt"
```

Run for `<CONFIG>` in `tabpfn_synth_tilt`, `tabpfn_synth_uniform`, `tabpfn_real_tilt`, `tabpfn_real_uniform`. Pull each `ckpt_<CONFIG>.pt` via `kaggle kernels output`.

- [ ] **Step 2: Held-out eval per checkpoint** (+ the released baseline). One kernel each, mounting the weights dataset, using `--loaded-checkpoint` (baseline uses no checkpoint):

```
... push_run.py --slug tabzz-eval-<CONFIG> --dataset killerzax1/tabpfn-v3-weights \
  --command "... TABPFN_MODEL_CACHE_DIR=/kaggle/working/tpfn ... \
python -m experiments.tabarena.run --pool held_out --allow-held-out --mode in_context \
  --benchmark beyondarena --split-types random --reward tabpfn --device cuda \
  --splits-per-task 3 --num-quantiles 99 --max-context 4096 --max-instances 10000 \
  --loaded-checkpoint /kaggle/input/datasets/killerzax1/<ckpt-dataset>/ckpt_<CONFIG>.pt \
  --out /kaggle/working/heldout_<CONFIG>.csv"
```

(Checkpoints from Step 1 must be re-uploaded as a small private dataset, or the eval kernel clones them from `/kaggle/working` of the training kernel via `kernel_sources`. Simplest: pull each `ckpt_*.pt` locally, bundle into one private dataset `killerzax1/tabzz-ckpts`, mount it in the eval kernels.)

- [ ] **Step 3: Comparison script**

```python
# experiments/local/compare_tilt_uniform.py
"""Read the held-out eval CSVs and print the tilt-vs-uniform verdict.

Criterion A: paired mean held-out CRPS, real_tilt vs real_uniform (and the
synthetic pair as the null control). Criterion B: the same restricted to the
tilted-region rows (ref_score < crps, i.e. TabPFN beat the model).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def _load(tag: str) -> pd.DataFrame:
    return pd.read_csv(Path("kaggle/output") / f"heldout_{tag}.csv")


def _paired(tilt: pd.DataFrame, unif: pd.DataFrame, mask=None) -> tuple[float, float, int]:
    key = ["task_id", "repeat", "fold"]
    m = tilt.merge(unif, on=key, suffixes=("_tilt", "_unif"))
    if mask is not None:
        m = m[mask(m)]
    diff = m["crps_tilt"].to_numpy() - m["crps_unif"].to_numpy()
    return float(diff.mean()), float(diff.std(ddof=1) / max(len(diff), 1) ** 0.5), len(diff)


def main() -> None:
    for pair in (("tabpfn_real_tilt", "tabpfn_real_uniform"),
                 ("tabpfn_synth_tilt", "tabpfn_synth_uniform")):
        t, u = _load(pair[0]), _load(pair[1])
        mean, se, n = _paired(t, u)
        print(f"[A] {pair[0]} - {pair[1]}: mean CRPS diff = {mean:+.4f} ± {se:.4f} (n={n})")
        tr_mean, tr_se, tr_n = _paired(t, u, mask=lambda m: m["ref_score_tilt"] < m["crps_unif"])
        print(f"[B] tilted-region slice: {tr_mean:+.4f} ± {tr_se:.4f} (n={tr_n})")
    print("Negative [A] on the real pair (beyond ~2*SE) = tilting helped.")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the comparison after pulling all CSVs**

Run: `conda run -n tabzz python -m experiments.local.compare_tilt_uniform`
Expected: prints the four lines (real A, real B, synth A, synth B). Verdict: real-pair [A] mean CRPS diff negative beyond ~2·SE ⇒ tilting helped; synthetic pair ≈ 0 confirms the effect is real-data-only.

- [ ] **Step 5: Commit the analysis script** (only the tracked file; `kaggle/` stays local)

```bash
git add experiments/local/compare_tilt_uniform.py
git commit -m "feat(analysis): tilt-vs-uniform held-out CRPS comparison"
```

---

## Self-Review

**Spec coverage:**
- RealDataPrior (spec §Design/new component) → Task 1. ✓
- `regret_tabpfn` reward + `data`/prior axis + 4 configs (spec §Wiring, §Matrix) → Task 3. ✓ (realized as `prior="real"`, the natural fit for the existing `prior` field, rather than a separate `data` field — same behavior, less surface.)
- Checkpoint save (spec §Wiring) → Task 2. ✓
- Held-out eval reuse (spec §Evaluation) → Task 4 (`LoadedCheckpointPredictor` + `--loaded-checkpoint`), because `run.py --checkpoint` feeds TabICL-native format which our `state_dict` save is not. ✓
- Success criteria A + B (spec §Success) → Task 6 comparison script. ✓
- Compute: local smoke then Kaggle T4 (spec §Compute) → Tasks 5, 6. ✓
- Leakage: dev-only training, held-out eval, `train_sizes.min()` (spec §Data flow) → RealDataPrior draws dev ids only (Task 2 `_make_prior`); eval uses `--pool held_out --allow-held-out`. ✓

**Placeholder scan:** no TBD/TODO; every code step shows full code; commands have expected outcomes.

**Type consistency:** `RealDataPrior.sample(batch_size, *, generator)` matches the `Prior` ABC; `save_checkpoint(model.module, optimizer, epoch, loss, path)` matches `checkpoint.py`; `LoadedCheckpointPredictor.predict(X_num, y_std, split, test_batch)` matches the `Predictor` protocol; `forward_train` returns `(1, n_test, m)` as used in `FinetunePredictor`.

**Known follow-ups (out of scope, noted in spec):** saddle variant, non-IID splits, GBDT-vs-TabPFN reference cross-comparison.
