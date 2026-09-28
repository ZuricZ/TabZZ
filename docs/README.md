# TabZZ docs

**Project status in one read:** [`reports/2026-09-27-post-training-report.md`](reports/2026-09-27-post-training-report.md).
It gives the conclusions of the D1 post-training work so far: the corpus result, why the regret
tilt does not help, and what comes next.

**Start here:** [`design/2026-09-24-d1-audit-and-reset-design.md`](design/2026-09-24-d1-audit-and-reset-design.md).
It is the current plan. It records the 2026-09-24 audit, the bug-fix list (Phase 1), the
repositioned method and the evaluation protocol. **It supersedes the earlier D1 results.**

Other places that hold docs:
- `paper/adversarial-post-training.tex` is the paper.
- `experiments/paper1/RESULTS.md` is the experiment log.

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
| [2026-09-27-synthetic-oracle-tilt-design](design/2026-09-27-synthetic-oracle-tilt-design.md) | **current** (approved 2026-09-27) | Synthetic-only post-training; tilt by regret against the cause-conditional Oracle (MC over generator noise); matched batch streams; calibration metrics |
| [2026-09-28-tilt-normalizer-decision](design/2026-09-28-tilt-normalizer-decision.md) | **decided** (not implemented) | Replace per-batch SNIS with a running normalizer Ẑ + fixed β + Pareto-k̂; accumulation only for memory at 10k rows |
| [2026-09-24-d1-audit-and-reset-design](design/2026-09-24-d1-audit-and-reset-design.md) | **current** (approved 2026-09-24) | Audit findings F1–F19, conceptual issues, family-mixture repositioning, eval protocol |
| [2026-06-04-tabzz-design](design/2026-06-04-tabzz-design.md) | reference | Original D1/D2 architecture and seams. The D1 claims are superseded by the audit |
| [2026-06-04-learnable-hp-prior-design](design/2026-06-04-learnable-hp-prior-design.md) | historical | φ prior. Has the log_std init bug (audit F5) |
| [2026-06-20-decoupled-icl-design](design/2026-06-20-decoupled-icl-design.md) | historical | Signal/noise heads plus signal regret. Its "exact anti-collapse" claim is refuted (audit §4.7) |
| [2026-07-18-tabpfn-regret-tilt-method-test-design](design/2026-07-18-tabpfn-regret-tilt-method-test-design.md) | historical | Its results are invalidated by audit F1 and F2 |
| [2026-07-19-reshaping-fidelity-ablation-design](design/2026-07-19-reshaping-fidelity-ablation-design.md) | historical | Its results are invalidated by audit F5 and F6 |

### plans/

Every plan except the first is **historical**. Each executes the spec with the same topic.

| Doc | Executes |
|---|---|
| [2026-09-27-synthetic-oracle-tilt-plan](plans/2026-09-27-synthetic-oracle-tilt-plan.md) | synthetic-oracle-tilt-design (**current**) |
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
| [2026-06-16-paper-referee-report](reviews/2026-06-16-paper-referee-report.md) | reference | Referee-style review of the paper. Its citation and over-claim fixes are still open |
| [2026-07-15-section5-reshaping-code-audit](reviews/2026-07-15-section5-reshaping-code-audit.md) | historical | Section-5 code vs paper. Items 1–2 fixed on `feat/reshaping-fidelity` |

The full 2026-09-24 audit lives in the current design doc, not here.

### reports/

| Doc | Status | Notes |
|---|---|---|
| [2026-09-27-post-training-report](reports/2026-09-27-post-training-report.md) | **current** | D1 conclusions: corpus post-training −0.49%; regret tilt null at ESS 0.5/0.8/0.9; next is the synthetic tilt |

### research/

| Doc | Status | Notes |
|---|---|---|
| [2026-09-24-literature-comparison](research/2026-09-24-literature-comparison.md) | **current** | Every citation checked against its source. Covers APT, PAIRED, Real-TabPFN, Mitra, O'Prior, Decoupled PFNs, DRO/meta-learning. What overlaps with our approach, and what remains novel |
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
