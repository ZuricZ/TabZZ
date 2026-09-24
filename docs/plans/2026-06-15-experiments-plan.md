# Experiments & Path to SOTA — Paper 1 (cost-aware)

**Date:** 2026-06-15 (rev. 2026-06-16: added ICML/ICLR rigor layer)
**Target venue:** ICML / ICLR main track (fallback: TMLR — same experiments, no
novelty fight). **Compute:** local RTX 3050 Ti (4 GB) for the gate; rented H100
for the real checkpoint. **Cloud is paid out of pocket — every cloud run below is
justified, gated, and costed.** The whole point of the post-training framing is
that the expensive object (the checkpoint) is inherited: real runs are *hours,
not days*.

---

## 0a. What clears the ICML/ICLR bar (read first)

The theory is already at conference quality; acceptance now turns on three things,
and this plan is organized to deliver exactly them. Map every run below to one:

1. **The decisive ablation must win.** Tilt vs. *compute-matched* uniform
   continued training (S1.A vs S1.B). If this is flat, the paper has no claim —
   reviewers look for it first. This is the single most important number.
2. **Statistical rigor the tabular community demands.** Mean-only tables get
   desk-rejected by this crowd (the TabArena / TabICL reviewers). Every headline
   and ablation number needs **≥3 seeds, error bars, a paired significance test,
   and a critical-difference (rank) diagram** across the benchmark suite. Budgeted
   in Stage 3 (expanded below).
3. **Novelty defended, not asserted.** The DRO tilt and the non-crossing head are
   *known tools*; the contribution is the **regret-vs-GBDT reward** + the
   **post-training reduction**. The experiments that carry novelty are therefore
   (a) the regret-reward ablation (vs raw-loss / vs oracle / vs progress) and
   (b) the head **head-to-head vs post-hoc sort/isotonic at matched architecture**
   — both promoted to first-class below.

**Scope discipline (do this before running anything).** The paper currently spans
~7 ideas. For ICML/ICLR, demote to appendix/ablation: generator shaping
(REINFORCE/reparam) and the Cramér ridge (η). Headline spine = *regret-tilted
post-training of released TabICL v2 + proper non-crossing head, validated*. A
focused paper that nails one claim beats a sprawling one. The grid below reflects
this: shaping and ridge are Stage-2 ablations only, never on the critical path.

---

## 0. The one claim everything serves

> **Post-training TabICL v2 with the tilted prior + CRPS/non-crossing head beats
> vanilla TabICL v2 on regression** — CRPS/NLL primary, RMSE secondary — on
> TabArena-regression and the 2026 proper-scoring benchmarks, with the **largest
> gains on the tilted region** (datasets where v2 loses to a tuned GBDT),
> **without regressing on the easy bulk**, and with **quantile-crossing rate ≡ 0**
> by construction.

That is falsifiable and does not require winning every column. "SOTA" here =
beating the current SOTA checkpoint (v2) on its own competitive distributional
metric, with the gain localized where v2 was losing to trees.

---

## 1. LOCAL GATE — must pass before *any* cloud spend

All on `ModelConfig.tiny()` / CPU / the 3050 Ti. Cost: $0. If any L1/L2 check
fails, **do not rent a GPU** — the mechanism is broken and cloud will only burn
money confirming it.

### L0 — Correctness (extend the test suite; all green)
The 49 existing tests stay green, plus the new ones from the code plan:
- Head: monotone under random weights; crossing rate ≡ 0; median recovered at τc.
- CRPS: matches brute-force O(levels²); sharp-at-truth → ≈0; ridge=0 when η=0.
- `ScoringRule`: NLL conformance; OracleBaseline backward-compat.
- Tilt: ESS(0)=N; ESS↓ monotone in β; solver hits target ±1%; LSE-stable.
- Round scheme: SNIS weights `requires_grad=False`; `rounds=1,β=0,γ=0` == baseline loop.
- LoRA: rank-0 == baseline exactly; only adapter params trainable; merge==adapter forward.
- Reparam/REINFORCE: finite-difference agreement on a toy φ; reparam `∇_φ`≠0.

**Pass = full suite green.** This is the cheapest insurance you have; keep it green.

### L1 — Mechanism diagnostics on `tiny()` (synthetic, minutes each)
These prove the *machinery does what the theory says* before scaling:

| # | Check | Pass criterion |
|---|---|---|
| L1.1 | Tilt concentrates mass | ESS drops as β rises; top-weighted datasets are the high-regret ones |
| L1.2 | Regret descent over rounds | tilted positive-regret mass non-increasing over ≥3 rounds (smoke from C5) |
| L1.3 | Self-correction | as model improves on round-k tilt, k+1 mass migrates to new datasets |
| L1.4 | Crossing eliminated | crossing rate exactly 0 with the head; nonzero with the baseline head |
| L1.5 | Ridge direction | raising η widens predictive intervals / PIT flattens toward under-confidence |
| L1.6 | Distillation anti-forgetting | γ>0 keeps un-tilted-holdout loss from degrading vs γ=0 |
| L1.7 | Reward shift-invariance | adding a constant to ℓ and ℓ^ref leaves SNIS weights unchanged |

### L2 — The predictive signal (tiny checkpoint, the real go/no-go)
The single result that predicts cloud success, run on a **small from-scratch or
reduced-`embed_dim` checkpoint** (not the real one):

> **L2.1 — Tilted post-training reduces tilted-region regret on a synthetic
> holdout, without raising loss on the uniform holdout.** Compare to uniform
> (non-tilted) continued training at *matched steps*.

**GO/NO-GO:** proceed to cloud only if L2.1 shows tilt > uniform on the tilted
region AND no-regression on the bulk, on at least the tiny model. If tilt ≈
uniform here, it will almost certainly be ≈ on the real checkpoint too — fix the
mechanism first.

---

## 2. CLOUD PLAN — H100, gated and minimal

**Price anchors (verify at rent time — these move):** H100 spot ≈ $1.0–1.5/hr,
on-demand PCIe ≈ $2/hr, SXM ≈ $2.7–3.3/hr (RunPod/Lambda/Spheron, mid-2026).
Plan around **~$2/hr**; prefer **spot + checkpoint-resume** for the long runs.

> **Calibrate before committing.** The pre-flight smoke gives you real
> per-step wall-clock on the actual checkpoint; multiply that out before
> launching Stage 1–3. Do not trust the hour estimates below blindly — they are
> order-of-magnitude.

### Stage 0 — Pre-flight smoke (1 run, ~0.5–1 h, ≈ $1–2)
One LoRA post-training run, headline config, **few rounds / few steps**, on the
real v2 checkpoint. Goal: it runs, fits in 80 GB, logs ESS/regret, and gives a
per-step time to extrapolate cost. **Kill if OOM or per-step time implies a
config would exceed your budget.**

### Stage 1 — The two decisive runs (the paper lives or dies here)
| Run | Config | Why | Est. |
|---|---|---|---|
| S1.A **Headline** | tilt + CRPS + monotone head + LoRA r=16 + γ>0, GBDT regret reward | the method | ~3–6 h |
| S1.B **Uniform control** | same compute, **no tilt** (uniform p_φ0) continued training | the ablation reviewers *will* demand — proves the tilt, not the extra compute, is what helps | ~3–6 h |

Then **evaluate both** (Stage 4). If S1.A does not beat S1.B on tilted-region
CRPS, **stop and diagnose** before spending on the grid. Subtotal ≈ $12–24.

### Stage 2 — Ablations reviewers demand (only after Stage 1 wins)
Each is a *single* LoRA run (~3–6 h, ≈ $6–12). Run only the cells that change one
axis from the headline:

| Axis | Cells (beyond headline) | Runs | Carries |
|---|---|---|---|
| **Head (novelty)** | independent-quantile head **+ post-hoc sort** and **+ isotonic**, *same CRPS objective, same arch* | 2 | proves the head, not just CRPS, is the win; crossing≡0 vs nonzero |
| **Reward (novelty)** | raw-loss reward (APT-style); OracleBaseline; ProgressBaseline | 3 | proves *regret* reward beats raw loss / shows the noise-floor cancels |
| Loss | v2-pinball control; +ridge η-sweep {small, med} | 3 | metric-sensitivity + robustness/sharpness dial |
| Update | LoRA r ∈ {4, 64}; (full-FT-last-block optional) | 2 | rank-sweep plot; rank-too-small failure mode |
| Anchor | γ=0 (vs headline γ>0) | 1 | distillation anti-forgetting |

≈ 11 runs → ≈ $65–130. The **Head and Reward rows are non-negotiable** — they are
where the novelty is defended; do not drop them even if budget is tight. Drop or
thin the Loss/Update/Anchor sweeps if their Stage-1 diagnostic signal is flat. The
η-sweep, rank-sweep, and head-vs-sort plots are the three most worth keeping.

> **Why raw-loss reward is now a first-class cell:** APT's closest claim is an
> adversary on raw signal. Showing raw-loss tilting drifts toward / wastes budget
> on high-noise datasets while regret tilting does not is the experiment that
> *empirically* establishes your core conceptual contribution. Run it on `tiny()`
> first (it may be demonstrable for $0 in L1).

### Stage 3 — Statistical rigor (the difference between accept and "weak reject")
This crowd rejects mean-only tables. Minimum viable rigor:

- **Seeds:** ≥3 seeds on **S1.A, S1.B, and the two novelty cells** (head-vs-sort,
  raw-loss reward) — not the headline alone. The decisive claims need error bars;
  one-off ablations can stay single-seed. ~6–8 extra training runs (~3–6 h each).
- **Significance:** report **paired Wilcoxon signed-rank** (per-dataset CRPS,
  post vs vanilla v2, and S1.A vs S1.B) with the test statistic and p-value, not
  just deltas. Per-dataset pairing is what makes "wins where it was losing"
  credible.
- **Critical-difference / rank diagram** across the full benchmark suite (Friedman
  + Nemenyi or autorank), the standard TabArena-style presentation, comparing
  {v2, v2+uniform, ours, GBDT, TabPFN}. This is the figure reviewers expect.
- **Aggregation honesty:** report per-dataset distributions (box/violin), not only
  means; normalized CRPS so datasets are comparable; and explicitly the **tilted
  subset vs easy bulk** split.

≈ $36–60. This stage is *not* optional for ICML/ICLR — fold its cost into the
"unavoidable" bucket alongside Stage 1.

### Stage 4 — Benchmark evaluation (inference, cheaper GPU OK)
Inference of each kept checkpoint on **TabArena-regression** + the **2026
proper-scoring benchmarks** (distregeval / ScoringBench / CDE-bench dataset
lists) + a uniform synthetic holdout. Inference is lighter than training and can
run on a cheaper GPU (A100/4090) or batched on the same H100 between training
runs. Budget a few hours total; ≈ $10–30.

### Rough total
Stage 0–4 ≈ **$135–290** for an ICML/ICLR-grade evidence set on ~$2/hr spot
(higher than the original $85–215 because Stage 2 now carries the two novelty
cells and Stage 3 is real statistical rigor, not seeds-on-headline-only). The
**unavoidable core for a credible submission** is Stage 1 (decisive ablation) +
the Head/Reward novelty cells + Stage 3 seeds on those four ≈ **$70–120**;
everything else is conditional on Stage 1 winning. For a TMLR fallback you can
trim the critical-difference diagram and some sweeps, dropping ~$30–50.

---

## 3. What "beats" means per benchmark (the SOTA bar)

| Comparison | Metric | Bar to clear |
|---|---|---|
| **vs vanilla TabICL v2** (the headline) | CRPS, NLL | strictly lower, aggregate AND on tilted region; ≥ on easy bulk |
| **vs v2 + uniform continued training** | CRPS | strictly lower on tilted region at matched compute |
| **vs tuned GBDT ensemble** | CRPS/RMSE | close the gap on the tilted region (the money plot: positive-regret mass → 0) |
| **vs TabPFN v2.5** | CRPS/NLL | competitive (not required to win; context) |
| **Crossing rate** | fraction non-monotone | ≡ 0 (vs nonzero for v2) — free, report it |
| **Calibration** | PIT histogram across η | flat at default; quantify the ridge's under-confidence trade |
| **No-regression** | uniform holdout + easy half | no degradation vs θ0 |

Headline figure = the **regret-vs-GBDT histogram before/after post-training**:
mass shifting from positive regret toward zero, concentrated on the tilted
region. That single plot is the paper.

---

## 4. Cost-control tactics (because it's your money)

- **Gate hard at L2 and Stage 1.** ~80% of the risk is killed for $0 (local)
  and the next decision point costs ~$15. Never launch the grid before Stage 1 wins.
- **Spot + frequent checkpointing**, resume on pre-emption — the long runs are
  interruptible.
- **Calibrate from the smoke run**, then set a hard wall-clock cap per run.
- **Separate train vs eval GPUs** — eval (inference) doesn't need an H100.
- **Tiny variant of every config** must pass a <10-min CPU smoke (`smoke_all.sh`)
  so no cloud run is the first time a config is exercised.
- **Reuse checkpoints for eval** — score once across all benchmarks in one pass.
- **Drop flat axes** — if the η-sweep or rank-sweep is flat at two points, don't
  fill in the rest.
- **Reference fit is CPU** — fit the GBDT reference locally/CPU-side; don't pay
  GPU time for it.

---

## 4a. Deliverables → what goes in the paper

Map every kept result to a float so nothing is run that the paper can't use. This
is the camera-ready skeleton; fill cells as runs land.

| # | Float | Source | Establishes |
|---|---|---|---|
| **Fig 1** | Regret-vs-GBDT histogram, before/after, tilted region highlighted | Stage 4 eval of S1.A | the money plot — positive-regret mass → 0 |
| **Fig 2** | Critical-difference / rank diagram, full suite | Stage 3 | standing vs v2 / uniform / GBDT / TabPFN |
| **Fig 3** | Rank-sweep (LoRA r) and η-sweep (CRPS + PIT calibration) | Stage 2 | capacity vs anti-forgetting; robustness/sharpness dial |
| **Tab 1** | Headline: CRPS/NLL/RMSE, ours vs v2 vs uniform vs GBDT, aggregate + tilted + bulk, ±seeds, Wilcoxon p | Stage 1+3 | the central claim with significance |
| **Tab 2** | Head head-to-head: ours vs independent+sort vs +isotonic; CRPS + **crossing rate** | Stage 2 Head row | the head is the win, crossing ≡ 0 |
| **Tab 3** | Reward ablation: regret vs raw-loss vs oracle vs progress; + fraction of budget spent on high-noise datasets | Stage 2 Reward row + L1 | regret reward defends the core idea |
| **Tab 4** | No-regression panel: uniform holdout + easy-half, ours vs θ0 | Stage 4 | "targeted and safe," not asserted |

If a planned run maps to no float, don't run it. If a float has no run, it's a hole
a reviewer will find.

## 4b. Reproducibility (a scored axis at ICLR)
- **Release code + the post-trained LoRA adapter** (adapter is tiny; the base v2
  checkpoint is already public) and the exact synthetic-prior config / seeds.
- **Report real compute honestly**, including the **per-dataset GBDT reference
  fit** — it is CPU-side but recurs every scoring pass; tabulate total reference
  cost so the "modest hardware" claim survives scrutiny.
- One-command repro script for the headline cell + eval; pin env (the repo's
  `tabzz` conda env, PyTorch/CUDA versions).
- State SNIS bias / ESS-target / α=½ as **chosen operating points**, with the
  α-sensitivity shown (cheap: re-weight a fixed eval stream at several α offline).

---

## 5. Out of scope (paper 2)
Architecture (Haar tags, MLA) and full from-scratch pretraining. Pre-training
generator shaping (Phase 1 of the code plan) appears here only as the optional
**"tilt + REINFORCE shaping"** prior row in Stage 2 — run it only if Stage 1
already wins and you want the ablation; it is not on the path to the headline.
