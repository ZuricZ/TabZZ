# Design: Does TabPFN-regret tilting improve TabICL?

- **Date:** 2026-07-18
- **Status:** Approved (brainstorming) — pending implementation plan
- **Branch:** `tabpfn-reference`
- **Related:** `docs/design/2026-06-04-tabzz-design.md` (D1 adversarial prior refinement),
  memory `kaggle-tabpfn-weights-dataset`, `no-tilted-region-on-synthetic-prior`,
  `l2-gate-degenerate-at-tiny-scale`.

## Question

Does post-training TabICL-v2 with a **TabPFN-regret tilt** (up-weight the datasets where
TabICL loses to the TabPFN-v3 foundation model) produce a better model than an
identical-compute **uniform** control? Everything measured so far is a *diagnostic* — the
regret landscape scored on the frozen released checkpoint (`--mode in_context`,
`--reward tabpfn`). No model has been trained with the tilt. This spec covers the first
run of the actual method.

## Background: what is and isn't established

- The TabPFN-regret **signal** is present on real data: `tilted_frac` 0.57 (BeyondArena IID,
  ~1.2k train) to 0.75 (OpenML dev pool, ~148k train), versus ~0.10 on the synthetic TabICL
  prior. The tilted region — where TabPFN beats TabICL — lives on real/OOD data, not on the
  synthetic prior.
- The **effect of training with the tilt is untested.** The A/B harness exists
  (`experiments/paper1/`: `headline` = tilt, `uniform_control` = β=0), but it (1) trains on
  the synthetic prior only, (2) never saves a checkpoint, (3) has no `regret_tabpfn` reward.

## Success criteria (locked)

Post-train on the **dev** task pool; evaluate on the **held-out** task pool (partition already
fixed in `src/tabzz/eval/tabarena/partition.json`). Score with `--reward tabpfn` (CRPS).

- **(A) Head-to-head verdict.** "Tilting helped" ⇔ the tilt checkpoint's mean held-out CRPS
  beats the uniform checkpoint's, paired over (task, split), by more than the split-level
  noise. The uniform control absorbs "post-training on real data helped at all," isolating the
  tilt's contribution.
- **(B) Mechanism check.** Report the same comparison restricted to the held-out datasets in
  the **tilted region** (those where TabPFN beats TabICL). If the tilt works for the reason we
  think, the gain should concentrate there.

A **null result** (tilt does not beat uniform) is a valid outcome; the synthetic control and
the mechanism slice explain why.

## Design

### New component: `RealDataPrior`

`src/tabzz/priors/real_data_prior.py`, implementing the `Prior` ABC.

- **What it does:** each `sample(batch_size, generator)` draws `B` real datasets from the
  **dev** pool and returns a `SyntheticBatch` of shape `(B, T, H)` — the same contract as
  `TabICLPrior`.
- **How:** reuses `src/tabzz/eval/tabarena/loader.py` (task/data/splits) and
  `pipeline.py::preprocess_split` / `batch_from_split`. For each drawn dataset it subsamples
  `T` rows, splits train/test via the fixed split (recorded in `train_sizes`), pads features to
  the batch's common `H`, and emits the per-dataset active-feature count tensor `d`.
- **Depends on:** the `tabarena` loader and preprocessing only. Nothing downstream changes:
  `TiltedPrior(real_prior, model, baseline, crps)` and `RoundBasedScheme` consume it unchanged.
- **Determinism:** dataset draw and row subsample are driven by the passed `generator`.

Because it satisfies the `Prior` seam, the tilt / SNIS / LoRA / uniform-control machinery does
not know the data is real. The synthetic control (distribution B) keeps using `TabICLPrior`.

### Wiring (edits to existing files)

- `experiments/paper1/configs.py`:
  - add `"regret_tabpfn"` to the reward→baseline map (`make_baseline` already builds
    `TabPFNRegretBaseline`; it is a strictly-proper CRPS reference so D1×D2 propriety holds);
  - add a `data: "prior" | "real"` field to the config dataclass (default `"prior"`);
  - add four configs: `{synthetic, real} × {tilt, uniform_control}` with `reward="regret_tabpfn"`,
    `loss="crps"`, `update="round"`, LoRA rank 16, monotone head — matching the existing
    `headline`/`uniform_control` recipe, differing only in `data` and (β=1 vs β=0).
- `experiments/paper1/run_experiment.py`:
  - select `RealDataPrior` vs `TabICLPrior` from `cfg.data`;
  - call `save_checkpoint(model, optimizer, path)` after training (currently absent). Path
    encodes config name + seed under `runs/paper1/checkpoints/`.

### Evaluation (no new code)

Reuse `experiments/tabarena/run.py --checkpoint <ckpt> --pool held_out --allow-held-out
--reward tabpfn`. The in-context predictor already accepts a local checkpoint via
`RealTabICLRegressor(model_path=...)`. Run each checkpoint; collect the per-split CSV; compute
(A) overall paired CRPS and (B) the tilted-region slice from the per-split records.

### Experiment matrix (5 checkpoints)

| id | data | tilt (β) | note |
|---|---|---|---|
| `baseline` | — | — | released checkpoint, no post-training |
| `synthetic_tilt` | synthetic prior | 1 | expected-null control |
| `synthetic_uniform` | synthetic prior | 0 | control's control |
| `real_tilt` | real dev pool | 1 | **primary** |
| `real_uniform` | real dev pool | 0 | **primary control** |

Primary verdict: `real_tilt` vs `real_uniform` (criterion A) + tilted-region slice (B).
Secondary: the synthetic pair should show ~no tilt effect, confirming the signal is real-data-only.

## Data flow & leakage

- Post-training draws datasets from the **dev** pool only; evaluation is on the **held-out**
  pool only (fixed task partition — no held-out peeking during development).
- Within any dataset, train/test are split via `train_sizes.min()` (repo invariant) so no
  test row conditions the model.
- `RealDataPrior` must never surface held-out tasks.

## Compute plan

1. **Local smoke (RTX 3050, 4 GB):** `ModelConfig.tiny()`, a handful of dev datasets, 1 round,
   β∈{0,1}. Goal: prove the `RealDataPrior` → `TiltedPrior` → `RoundBasedScheme` loop runs,
   the checkpoint saves and reloads, and the eval path scores it. Not a credible result.
2. **Real run (Kaggle T4, 16 GB):** all 4 post-training configs via `push_run.py` with the
   private TabPFN weights dataset mounted (`TABPFN_MODEL_CACHE_DIR` recipe). Save checkpoints
   to `/kaggle/working`, pull them back, then run the 5 held-out evals.

`RoundBasedScheme` freezes regret per round, so `TabPFNRegretBaseline` is invoked only a few
times per run (not every step) — the reference cost is bounded.

## Invariants to respect

- `Loss.__call__` returns unreduced `(B,)`; reduction stays in the caller.
- `col_feature_group=False` in `TabICLModel` — required for the per-dataset active-feature `d`
  tensor that `RealDataPrior` emits.
- Only `src/tabzz/adapters/` imports `tabicl`.
- `TiltedPrior.sample` toggles `self.model.module.training` (not `self.model.training`).
- No `from __future__ import annotations`; Python 3.13 modern types; Google docstrings.

## Risks

- **Variable feature count `H` across real datasets** — padding + `d` must be correct or the
  forward silently degrades. Covered by a unit test asserting the padded batch matches a
  single-dataset forward.
- **LoRA checkpoint fidelity** — a reload must reproduce the trained model's predictions;
  assert in the smoke.
- **Small held-out task count → noisy verdict** — mitigate with multiple splits/seeds and
  paired comparison; report the noise band.
- **Null result** — accepted outcome; the design is built to explain it, not just detect it.

## Out of scope

- The saddle/`AlternatingScheme` variant (round-based only for the first test).
- Non-IID (grouped/temporal) post-training — a follow-up once the IID verdict is in.
- GBDT-reference comparison — separate axis, already available via `reward="regret"`.
