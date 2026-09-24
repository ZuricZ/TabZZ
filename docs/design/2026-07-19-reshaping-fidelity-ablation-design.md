# Design: Faithful φ-reshaping (Section 5) + reshaping ablation

- **Date:** 2026-07-19
- **Status:** Approved (brainstorming) — pending implementation plan
- **Branch:** `feat/reshaping-fidelity` (off `tabpfn-reference`)
- **Related:** `docs/reviews/2026-07-15-section5-reshaping-code-audit.md` (the audit this fixes),
  `experiments/paper1/RESULTS.md`, memory `tabpfn-tilt-method-test-status` (the closed
  post-training path).

## Goal

Make the D1 prior-reshaping φ-player (`AlternatingScheme` + `LearnableHPPrior`) faithfully
implement the paper's `shapingobj`, then run the reshaping ablation (φ-player on vs frozen at
φ₀, same compute) and judge it on (a) synthetic diagnostics — does φ actually move now — and
(b) a real held-out verdict — does shaping the prior yield an FM that generalizes better. The
model stack is the fixed D2 substrate (CRPS loss + monotone non-crossing head); the ablation
tests the D1 reshaping axis only. This composition is valid because CRPS is strictly proper.

## Background: the audit's two blocking gaps

The estimators (score-function, pathwise, reward) are faithful, but the **trust region deviates
from `shapingobj`**, which makes the φ-penalty ~N× too weak, so φ is currently held back by hard
`clamp_phi` rails rather than the intended temperature-tied trust region:

- **(item 1) KL coefficient is not `1/β`.** `alternating.py:180` uses a fixed
  `guard_cfg.kl_weight = 0.1`, never bound to `1/effective_beta` — so under `beta_mode="ess"`
  (β re-solved each step) the penalty does not track the temperature the equation ties it to.
- **(item 2) Score term summed without `1/N`.** `alternating.py:170` does
  `-pseudo_loss.sum()` while the `kl`/`entropy` guards are `O(1)`, so the effective penalty is
  `kl_weight/N`. Must be fixed *with* item 1 — changing one alone just relocates the mismatch.

Lesser audit items (reparam bias, `enum` unimplemented, stale TODO) are out of scope here.

## Branch strategy

Branch `feat/reshaping-fidelity` off **`tabpfn-reference`**. The ablation reuses infra that lives
only there — `run_experiment --out` checkpoint save, `LoadedCheckpointPredictor` +
`--loaded-checkpoint`, the pytest `@slow` split — all direction-agnostic. The dead post-training
files (TabPFNRegretBaseline, RealDataPrior, tabpfn configs, `ModelConfig.pretrained`) sit unused
and are isolated; what to drop is decided at the eventual merge to master. Delete the three
fully-merged stale branches (`feat/pretrain-shaping`, `rmse-regret`, `feat/post-training`).

One reuse wrinkle: `run.py`'s `--loaded-checkpoint` currently hardcodes `pretrained=True`
(grouped arch, for the post-training checkpoints). The reshaping model is **from-scratch**
(`col_feature_group=False`, monotone head, `pretrained=False`), so the eval must build the
predictor's `ModelConfig` to match — add a `--loaded-pretrained/--no-loaded-pretrained` flag
(default matching the from-scratch arch) rather than the hardcode.

## Component 1 — Bind the trust-region KL coefficient to `1/β`

- `config/base.py`: replace `LearnableHPConfig.kl_weight: float = 0.1` with
  `kl_scale: float = 1.0` — a multiplier on `1/β` (documented: the penalty coefficient is
  `kl_scale / effective_beta`). Keep `entropy_weight` as-is (the entropy floor is a separate
  rail, not part of `shapingobj`).
- `training/scheme/alternating.py`: in the guard block (`:178-182`), change
  `+ self.guard_cfg.kl_weight * kl` to `+ (self.guard_cfg.kl_scale / effective_beta) * kl`.
  `effective_beta` is already computed at `:90`/`:109`.
- Test (`tests/test_shaping.py` or `test_scheme.py`): the KL-term gradient magnitude scales as
  `1/β` — run one φ-step at two `effective_beta` values (e.g. via fixed `beta_mode`) and assert
  the KL contribution to `phi.grad` scales inversely with β.

## Component 2 — Normalize the score term by `N`

- `training/scheme/alternating.py:170`: `phi_loss = -pseudo_loss.sum()` →
  `phi_loss = -pseudo_loss.mean()` (÷ batch_size), so the data term and the `O(1)` guards live at
  the same scale and match `reinforce`'s `1/N`.
- `priors/shaping.py`: update the `reinforce_grad` docstring usage example from
  `.sum().backward()` to `.mean().backward()` (the returned per-sample pseudo-loss is unchanged;
  only the reduction convention moves to the caller's `.mean()`).
- Test (`tests/test_shaping.py`): the existing sum-convention expectations
  (`test_reinforce_grad_matches_policy_gradient_direction`,
  `test_variance_reduction_lowers_gradient_variance`) are updated to the mean convention; add an
  assertion that the φ data-term gradient is invariant to batch size (mean, not sum).

Components 1 and 2 land together in one commit (the audit is explicit they are coupled).

## Component 3 — Ablation configs (`experiments/paper1/configs.py`)

A clean φ-on/φ-off pair, identical θ compute, saddle scheme (the φ-player only runs in
`_run_saddle`; `_run_round` has no `phi_optimizer`):

- `reshaping_on`: `prior="learnable"`, `update="saddle"`, `loss="crps"`, `reward="regret"`,
  `learnable_hp_cfg=LearnableHPConfig(phi_lr=1e-3)`.
- `reshaping_off`: identical, but `learnable_hp_cfg=LearnableHPConfig(phi_lr=0.0)` — the learnable
  prior is built and sampled identically, but φ never updates (stays at φ₀). Same θ updates, same
  reference cost; the *only* difference is whether the prior moves.

Both get `_tiny` smoke variants. `reward="regret"` uses the GBDT reference (consistent with the
D1 tilt); `oracle` (raw-loss target) is a follow-up ablation, not the first run.

## Component 4 — Evaluation

- **Diagnostics (synthetic, in-run).** `_run_saddle` already prints per-step `beta`, `ess_frac`,
  `mean_excess`. Add prior-drift logging: the φ HP means (e.g. `init_std`, `noise_std`) and a
  `kl_phi` (already computed) each eval step. Post-fix success = φ **moves**: on `reshaping_on`,
  `ess_frac` drops below ~0.95, `mean_excess` grows, and the HP means shift from φ₀; on
  `reshaping_off` they stay put. This is the direct check that the fixed trust region lets φ
  escape the clamps (the audit's whole point).
- **Verdict (real held-out).** Save both θ checkpoints (`--out`), then score each on the tabarena
  held-out panel (BeyondArena-IID + OpenML) via `--loaded-checkpoint`, `--reward crps` (proper),
  paired over splits. Success = `reshaping_on` held-out CRPS < `reshaping_off`, beyond ~2·SE.

## Compute

Local `tiny` smoke first: `reshaping_on_tiny` / `reshaping_off_tiny` on CPU — assert φ moves on
`on` and is static on `off`, and that train→save→load→eval runs end to end. Then the real pair on
Kaggle T4 (saddle full config ≈ 15 min/arm, per `RESULTS.md` Stage-1), seeds 0/1/2, held-out eval.

## Invariants to respect

- `Loss.__call__` returns unreduced `(B,)`; reduction in the caller.
- Only `src/tabzz/adapters/` imports `tabicl`.
- `TiltedPrior.sample` toggles `self.model.module.training`.
- From-scratch model uses `col_feature_group=False` + monotone head (the D2 substrate); no
  pretrained weights (that path is post-training-only and dead).
- Python 3.13 modern types; Google docstrings; no `from __future__ import annotations`.

## Risks

- **Null on synthetic, again.** The tilted region lives on real/OOD data; reshaping the synthetic
  prior toward "harder for the model" may still not help real held-out. Mitigation: the design
  already routes the verdict through real held-out and gates on the φ-moves diagnostic — if φ
  moves but held-out doesn't improve, that is itself the (honest) finding, cleanly separated from
  "the fix didn't bite."
- **φ still clamped.** If post-fix `ess_frac` stays ~0.98, the trust region is still not the
  binding constraint (hard rails are); investigate `clamp_phi` ranges before scaling up.
- **Reference cost.** `reward="regret"` fits a GBDT per batch; the saddle scheme's
  `reference_refresh_every` amortizes it — keep it > 1 for the full runs.

## Out of scope

- Audit items 3–6 (latent-KL wording, reparam de-bias, `enum`, stale TODO).
- The D2 axis (head/loss ablation) — held fixed here.
- The formal D1×D2 `ScoringRule`-protocol unification (not required; CRPS being proper suffices).
- Full from-scratch pretraining to released-TabICL quality (this is the saddle ablation, not a
  full pretraining run).
