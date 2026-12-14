# TabZZ documentation

Design documents, experiment reports and background notes for the project. The main results are in
the papers; the documents here give the details behind them.

**Start here**

- [Regret-based data reweighting for post-training](../paper/adversarial-post-training.pdf) is the
  main paper. Further training of TabICL-v2 lowers CRPS by about 0.45%, and concentrating it on
  high-regret datasets adds nothing to that gain.
- [The predictive distribution of TabICL-v2 is not a martingale](../paper/martingale-gap/martingale-gap.pdf)
  is a short companion paper.
- [Results report](reports/2026-10-05-wrapup-results.md): every number and diagnostic behind the
  main paper.
- [Experiment log](../experiments/paper1/RESULTS.md): the full history of runs. Results from before
  the [September 2026 audit](design/2026-09-24-d1-audit-and-reset-design.md) are superseded.

## Layout

| Folder | Contents |
|---|---|
| `design/` | Design specs: *what* we build and *why* |
| `plans/` | Step-by-step implementation plans, each executing a spec |
| `reviews/` | Reviews and audits of the code, the project and the paper |
| `reports/` | Project-level summaries of results and conclusions |
| `research/` | Literature notes and background |
| `theory/` | LaTeX theory notes, with rendered PDFs |

Files are named `YYYY-MM-DD-<topic>.md`, where the date is when the doc was written.

## Status of each doc

Status meanings:
- **current**: the one to act on.
- **reference**: still accurate background.
- **historical**: record of what was done; its conclusions may be superseded.

### design/

| Doc | Status | Notes |
|---|---|---|
| [2026-10-04-wrapup-analysis-paper-design](design/2026-10-04-wrapup-analysis-paper-design.md) | **current** (done 2026-10-05) | Close out D1 as an analysis paper: E1 corpus 5 seeds, E2 running-normalizer oracle tilt, E3 RTFM-style cell tilts (12 cells, GBDT and oracle reward, cells-uniform control); paper rewrite; v1 draft archived |
| [2026-09-27-synthetic-oracle-tilt-design](design/2026-09-27-synthetic-oracle-tilt-design.md) | historical (done; result null, see the wrap-up report) | Synthetic-only post-training; tilt by regret against the cause-conditional Oracle (MC over generator noise); matched batch streams; calibration metrics |
| [2026-09-28-tilt-normalizer-decision](design/2026-09-28-tilt-normalizer-decision.md) | historical (implemented as E2, with truncation before the Ẑ update) | Replace per-batch SNIS with a running normalizer Ẑ + fixed β + Pareto-k̂; accumulation only for memory at 10k rows |
| [2026-09-24-d1-audit-and-reset-design](design/2026-09-24-d1-audit-and-reset-design.md) | reference (audit still holds; its Phase-3 plan was replaced by the wrap-up) | Audit findings F1–F19, conceptual issues, family-mixture repositioning, eval protocol |
| [2026-06-04-tabzz-design](design/2026-06-04-tabzz-design.md) | reference | Original D1/D2 architecture and seams. The D1 claims are superseded by the audit |
| [2026-06-04-learnable-hp-prior-design](design/2026-06-04-learnable-hp-prior-design.md) | historical | φ prior. Has the log_std init bug (audit F5) |
| [2026-06-20-decoupled-icl-design](design/2026-06-20-decoupled-icl-design.md) | historical | Signal/noise heads plus signal regret. Its "exact anti-collapse" claim is refuted (audit §4.7) |
| [2026-07-18-tabpfn-regret-tilt-method-test-design](design/2026-07-18-tabpfn-regret-tilt-method-test-design.md) | historical | Its results are invalidated by audit F1 and F2 |
| [2026-07-19-reshaping-fidelity-ablation-design](design/2026-07-19-reshaping-fidelity-ablation-design.md) | historical | Its results are invalidated by audit F5 and F6 |

### plans/

Every plan is **historical** (all executed). Each executes the spec with the same topic.

| Doc | Executes |
|---|---|
| [2026-10-04-wrapup-analysis-paper-plan](plans/2026-10-04-wrapup-analysis-paper-plan.md) | wrapup-analysis-paper-design (done 2026-10-05) |
| [2026-09-27-synthetic-oracle-tilt-plan](plans/2026-09-27-synthetic-oracle-tilt-plan.md) | synthetic-oracle-tilt-design (done) |
| [2026-09-24-d1-audit-phase1-plan](plans/2026-09-24-d1-audit-phase1-plan.md) | d1-audit-and-reset-design, Phase 1 (done) |
| [2026-06-04-foundation-direction1-plan](plans/2026-06-04-foundation-direction1-plan.md) | tabzz-design (foundation + D1) |
| [2026-06-04-learnable-hp-prior-plan](plans/2026-06-04-learnable-hp-prior-plan.md) | learnable-hp-prior-design |
| [2026-06-09-plan-code](plans/2026-06-09-plan-code.md) | Paper-1 code pipeline (v1; superseded by v2) |
| [2026-06-09-plan-theory-writeup](plans/2026-06-09-plan-theory-writeup.md) | Paper-1 theory and writeup |
| [2026-06-15-plan-code-v2](plans/2026-06-15-plan-code-v2.md) | Pre-training and post-training code |
| [2026-06-15-experiments-plan](plans/2026-06-15-experiments-plan.md) | Paper-1 experiments (cost-aware) |
| [2026-06-15-phase0-d2-executable-plan](plans/2026-06-15-phase0-d2-executable-plan.md) | D2: ScoringRule, monotone head, CRPS |
| [2026-06-20-decoupled-icl-1-privileged-labels](plans/2026-06-20-decoupled-icl-1-privileged-labels.md) | decoupled-icl-design, part 1 |
| [2026-06-20-decoupled-icl-2-two-head-model](plans/2026-06-20-decoupled-icl-2-two-head-model.md) | decoupled-icl-design, part 2 |
| [2026-06-20-decoupled-icl-3-signal-regret-tilt](plans/2026-06-20-decoupled-icl-3-signal-regret-tilt.md) | decoupled-icl-design, part 3 |
| [2026-07-18-tabpfn-regret-tilt-method-test-plan](plans/2026-07-18-tabpfn-regret-tilt-method-test-plan.md) | tabpfn-regret-tilt-method-test-design |
| [2026-07-19-reshaping-fidelity-ablation-plan](plans/2026-07-19-reshaping-fidelity-ablation-plan.md) | reshaping-fidelity-ablation-design |

### reviews/

| Doc | Status | Notes |
|---|---|---|
| [2026-06-09-project-review](reviews/2026-06-09-project-review.md) | historical | Story, maths, architecture, roadmap |
| [2026-06-16-paper-referee-report](reviews/2026-06-16-paper-referee-report.md) | historical | Referee-style review of the v1 paper. Its must-cite and over-claim items were addressed in the 2026-10-05 rewrite |
| [2026-07-15-section5-reshaping-code-audit](reviews/2026-07-15-section5-reshaping-code-audit.md) | historical | Section-5 code vs paper. Items 1–2 fixed on `feat/reshaping-fidelity` |

The full 2026-09-24 audit lives in the current design doc, not here.

### reports/

| Doc | Status | Notes |
|---|---|---|
| [2026-10-05-wrapup-results](reports/2026-10-05-wrapup-results.md) | **current** | 5-seed confirmation: corpus and synthetic uniform both ~−0.45%; no tilt (real-data regret, E2 running-normalizer oracle, E3 RTFM-style GBDT/oracle cells) beats its uniform control; GBDT regret ≈0; oracle regret favours the lowest-noise MLP cells (whether these are learnable or unlearnable was not measured per cell; see the paper, Section 6.3). 16 tasks (task 31 excluded) |
| [2026-10-02-martingale-gap-report](reports/2026-10-02-martingale-gap-report.md) | **current** | TabICL-v2 regression is not a martingale (gap > null on every task, grows with steps); costs ~1% CRPS only at n=64; n=1024 gap is mostly AMP rounding |
| [2026-09-27-post-training-report](reports/2026-09-27-post-training-report.md) | historical (superseded by the wrap-up report) | D1 conclusions: corpus post-training −0.49%; regret tilt null at ESS 0.5/0.8/0.9; next is the synthetic tilt |

### research/

| Doc | Status | Notes |
|---|---|---|
| [2026-09-24-literature-comparison](research/2026-09-24-literature-comparison.md) | **current** | Every citation checked against its source. Covers RTFM (added 2026-09-29: already publishes the core D1 mechanism), APT, PAIRED, Real-TabPFN, Mitra, O'Prior, Decoupled PFNs, DRO/meta-learning. What overlaps with our approach, and what remains novel |
| [2026-06-19-finetuning-tabfm-findings](research/2026-06-19-finetuning-tabfm-findings.md) | reference | Notes on Rubachev et al., *On Finetuning TFMs* |
| [tabicl-architecture-notes](research/tabicl-architecture-notes.md) | reference | TabPFN and TabICL internals |

### theory/

| Doc | Status | Notes |
|---|---|---|
| [2026-06-20-decoupled-regret-theory](theory/2026-06-20-decoupled-regret-theory.tex) ([pdf](theory/2026-06-20-decoupled-regret-theory.pdf)) | reference, with a known error | The filter proposition is sound. The anti-collapse proposition is wrong at finite context (audit §4.7) |
| [2026-06-20-decoupled-pfn-regret](theory/2026-06-20-decoupled-pfn-regret.tex) ([pdf](theory/2026-06-20-decoupled-pfn-regret.pdf)) | reference | How the Decoupled-PFN construction maps onto TabICL's priors |
| [2026-06-04-tab-gan-v2](theory/2026-06-04-tab-gan-v2.tex) | historical | Early adversarial-prior formulation (source only) |

## Conventions

- New specs go in `design/` and their plans in `plans/`, sharing the date and topic.
- When a doc is superseded, update its status row here rather than deleting the doc.
- LaTeX build artifacts (`*.aux`, `*.log`, `*.out`, `*.synctex.gz`) are gitignored. Commit only
  `.tex` sources and the rendered `.pdf`.
