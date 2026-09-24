# Action Plan A — Theory & Writeup (Paper 1)

**Goal:** One LaTeX paper draft: *"Adversarial Post-Training of Tabular Foundation Models"*, merging `tab_gan_v2.tex` (KL-DRO tilt) and the Cramér/CRPS-DRO note into the three-trust-region post-training framework, per `2026-06-09-project-review.md` §3–§6.

**Working file:** `paper/adversarial-post-training.tex` (formerly `paper/adversarial-post-training.tex`; do not edit `tab_gan_v2.tex` in place — it stays as the D1 source note).
**Definition of done per task:** compiles with `pdflatex` (no errors), every theorem has a proof or proof sketch, every claim flagged [CITE] has a reference, and the task's acceptance check passes.

---

## T1 — Skeleton and notation

Create `adversarial-post-training.tex` with section skeleton: Abstract / 1 Introduction / 2 Related Work / 3 Setup / 4 Three Trust Regions, One Objective / 5 Post-Training Rounds and Regret Descent / 6 The Robust Loss (Cramér-DRO) / 7 Composition (Proper Scoring Rules) / 8 Practical Estimation / 9 Experiments (stub) / 10 Discussion.

Fix notation **once**, in §3, and use it everywhere:
- Checkpoint $\theta_0$; LoRA-adapted $\theta = \theta_0 + BA$, rank $r$.
- Prior $p_{\phi_0}$ over datasets $D$; latent SCM $\psi$; two-level hierarchy as in `tab_gan_v2.tex` Eq. (1).
- Predictive quantile function $Q_\theta(\cdot \mid D)$; CDF $F$; reference predictive $F_0(\cdot\mid D)$.
- Loss $\ell_\theta(D)$, reference loss $\ell^{\mathrm{ref}}(D)$, regret $g_k(D) = \ell_{\theta_k}(D) - \ell^{\mathrm{ref}}(D)$.

**Accept:** compiles; notation table in §3; no symbol used before definition.

## T2 — Port and correct the KL-DRO core (from `tab_gan_v2.tex`)

Port into §4/§8: Proposition 1 (exponential tilt, with proof), DV dual (Eq. 8), SNIS estimator (Eq. 11), REINFORCE shaping (Eqs. 13–15, marked *optional/ablation*).

Apply the corrections from review §5.5:
1. Eq. (4) baseline chain $\ell^{\mathrm{orc}} \le \ell^{\mathrm{Bayes}} \le \ell_\theta$ holds **in expectation over $D$**, not pointwise — restate with expectations.
2. Add a one-line remark: SNIS softmax is shift-invariant in $g$, so a reference model's global calibration offset cancels; only within-batch relative regret matters.
3. **Delete** Remark 1 (moving target) — superseded by T4.

**Accept:** Prop. 1 + proof present; both corrections in; no remaining reference to the moving-baseline caveat except a footnote pointing to §5 (rounds).

## T3 — Port and integrate the Cramér-DRO inner level

Port from the Cramér/CRPS-DRO note into §6:
- Definitions kept strictly distinct: Cramér distance $d_C^2(F,G) = \int (F-G)^2\,dy$ (CDF↔CDF) vs CRPS$(F,y) = d_C^2(F,\delta_y)$ (CDF↔observation).
- Gneiting–Raftery identity $\mathbb{E}_{Y\sim G}[\mathrm{CRPS}(F,Y)] = d_C^2(F,G) + \int G(1-G)$ as the bridge, labeled $(\star)$.
- Inner-DRO proposition: $\sup_{F: d_C^2(F,F_0)\le \eta'} \mathbb{E}_{Y\sim F}[\mathrm{CRPS}(Q_\theta,Y)]$ collapses to ridge-augmented CRPS $\mathrm{CRPS}(Q_\theta,y) + 2\eta\|Q_\theta - \tfrac12\|_{L^2}^2$, with the adversary $F^\star = F_0 + \eta - 2\eta Q_\theta$. Include proof.
- The symmetry argument (KL outside because dataset atoms are unordered / Cramér inside because $y$ is ordered; Bregman-generator invariances) as §4.2.
- **Add the underconfidence remark** (review §4.2): the ridge shrinks toward $Q\equiv\tfrac12$; $\eta$ is a robustness–sharpness dial; default $\eta=0$; calibration must be reported.

**Accept:** terminology audit passes (grep: no instance of "Cramér" applied to a CDF-vs-observation object); inner proposition has proof; underconfidence remark present.

## T4 — NEW: post-training rounds and the regret-descent lemma (§5)

This is the paper's main new theory. Write:
1. **Round structure:** for $k = 0,1,\dots$: freeze $g_k(D) = \ell_{\theta_k}(D) - \ell^{\mathrm{ref}}(D)$; tilt $\tilde p_k \propto p_{\phi_0} e^{\beta_k g_k}$; update $\theta_{k+1} = \arg\min_{\theta \in \theta_0 + \mathrm{rank}\text{-}r} \mathbb{E}_{\tilde p_k}[\ell_\theta]$ via SNIS.
2. **Remark (fixed reward):** within a round, weights are constants w.r.t. $\theta$ ⇒ the Eq.-(12) covariance term vanishes by construction; no two-timescale condition needed.
3. **Lemma (regret descent):** if each round achieves $\mathbb{E}_{\tilde p_k}[\ell_{\theta_{k+1}}] \le \mathbb{E}_{\tilde p_k}[\ell_{\theta_k}]$ and $\ell^{\mathrm{ref}}$ is fixed, then the tilted positive-regret mass $\mathbb{E}_{\tilde p_k}[\max(0, g_{k+1})]$ is non-increasing along rounds on the reachable support. State precisely, prove (or give honest proof sketch with the gap flagged), and discuss the failure mode when LoRA rank is too small to realize the descent step.
4. **RLHF correspondence table** (review §3.2) as a boxed paragraph.

**Accept:** lemma stated with explicit assumptions; proof or clearly-flagged sketch; RLHF table present.

## T5 — NEW: composition lemma (§7)

State and prove: D1 ∘ D2 anti-collapse is valid iff the per-dataset loss is a **strictly proper scoring rule**; the excess loss then decomposes as floor + divergence-from-optimal ($\mathrm{KL}$ for log score, $d_C^2$ for CRPS via $(\star)$), which is all Proposition 1's anti-collapse remark uses. Corollary: CRPS qualifies; heuristic distance-weighted ordinal CE does not (improper) — relegated to a remark. Note the ridge term is $\theta$-dependent but $y$-independent, so it shifts $g$ by a per-dataset constant — analyze whether this perturbs the tilt (it does, mildly: state how, recommend computing $g$ from un-ridged CRPS).

**Accept:** lemma + corollary with proofs; the ridge-in-reward subtlety explicitly resolved (decision: $g$ uses un-ridged CRPS).

## T6 — NEW: ESS↔Rényi-2 lemma (§8)

State and prove: for SNIS weights at inverse temperature $\beta$, $\log(N/\mathrm{ESS}(\beta)) = D_2(\hat{\tilde p}^\beta \,\|\, \hat p)$ (Rényi-2 of empirical tilt from empirical batch measure). Conclude: targeting $\mathrm{ESS} = \alpha N$ ⇒ a trust region in the same divergence family, solved by bisection (ESS is monotone decreasing in $\beta$ — prove monotonicity). Replaces the DV root-find as the recommended $\beta$ controller; keep DV as the population-level interpretation.

**Accept:** identity proven (it is exact for the empirical measures — verify, don't assert); monotonicity proven; recommendation stated.

## T7 — Forgetting anchor (§5 or §8)

Add the distillation objective: $\min_\theta \mathbb{E}_{\tilde p_k}[\ell_\theta] + \gamma\, \mathbb{E}_{p_{\phi_0}}[ d_C^2(Q_\theta, Q_{\theta_0}) ]$. One paragraph: Cramér-to-checkpoint keeps the geometry of §6; LoRA = hard/structural version, $\gamma$-anchor = soft version, of the same parameter-space budget. Define the **no-regression evaluation panel** here (uniform-prior holdout + easy half of benchmark).

**Accept:** objective displayed; soft/hard trust-region sentence present; panel defined.

## T8 — Related work (§2)

Required delimitations, ~1 paragraph each (links in review §9):
- **APT (arXiv 2502.04573)** — the critical one: heuristic GAN-style adversary vs our derived unique DRO tilt; no excess-loss reward (no principled noise-collapse defense); classification pretraining from scratch vs regression post-training of a SOTA checkpoint.
- TabICL v2 (2602.11139): 999-quantile pinball ≈ CRPS quadrature — be explicit that "use CRPS" is *not* our claim; crossing is.
- Fine-tuning TFMs (2506.08982, 2601.09654): LoRA effective; we add the adversarial data side.
- Real-TabPFN (2507.03971), Mitra (2510.21204): continued pretraining with real data / prior mixtures; we stay fully synthetic and checkpoint-relative.
- Eval benchmarks (2603.08206, 2603.29928, 2603.26611): they flag v2 crossing — our measuring instruments.
- DRO/entropic-risk and RLHF-KL classics for §4.

**Accept:** every paper above cited with the stated delimitation; APT paragraph reviewed for fairness (no strawman).

## T9 — Introduction, abstract, experiments stub, final pass

- Intro: lead with the RLHF-for-tabular framing and the three-budgets-one-objective display (review §3.1); the falsifiable claim of review §3.3 verbatim as the contribution statement.
- §9 Experiments: copy the grid + metrics table from review §7 as the pre-registered plan (to be filled by Plan B results).
- Final pass: compile clean; numbering consistent; every lemma referenced at least once from prose; spell-check; 8–10 pages excluding refs.

**Accept:** full compile; a fresh reader can state the paper's claim after the first page.

---

**Dependencies:** T1 → (T2, T3 parallel) → T4 → (T5, T6, T7 parallel) → T8 → T9.
**Out of scope:** Haar tags, MLA, anything pretraining-scale (paper 2 — separate plan when paper 1 is drafted).
