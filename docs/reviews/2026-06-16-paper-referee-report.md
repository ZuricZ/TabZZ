# Referee Report — *Adversarial Post-Training of Tabular Foundation Models*

**Reviewed file:** `paper/adversarial-post-training.tex` (1529 lines, theory + pre-registered experiment plan)
**Date:** 2026-06-16
**Scope requested:** math/logic rigor, literature positioning, writing/structure.

---

## 1. One-paragraph assessment

This is a strong, unusually careful *theory-and-method* paper. Its central move — re-deriving an adversarial data curriculum for prior-fitted networks from a KL trust region, then showing that "post-training a released checkpoint" collapses the two-player game into reweighted supervised fine-tuning — is clean, correct in its key steps, and well-motivated. The genuinely novel and valuable ideas are (a) **regret against a strong reference predictor (GBDT) as the reward**, which makes the training signal coincide with the competitive benchmark, and (b) the **"three freezes" reduction** that turns a fragile saddle-point problem into a monotone per-round procedure. The mathematics I checked is sound. The main weaknesses are not errors but **calibration of claims**: several "contributions" are standard results from the DRO / importance-sampling / non-crossing-quantile literatures repackaged, the novelty is over-stated in a few places, key related work is missing (boosting, Group-DRO/CVaR, incremental quantile networks), and there are no experiments yet. With tightened positioning and the empirical section filled in, this is a credible workshop-to-conference submission; as it stands it reads as a high-quality position/method paper.

**Recommendation (if submitted today):** major revision. The theory is publishable; the empirical void and the novelty over-claims are the blockers.

---

## 2. What is genuinely new vs. what is standard

A reviewer will immediately try to separate these, so you should do it first.

**Standard results (correct, but not your contribution — frame as "we use," not "we derive"):**

- **Proposition 1 (exponential tilt is the unique KL-DRO worst case)** is the textbook KL-constrained DRO result. It is exactly Hu & Hong (2013) — which you list as `hu2013kl` in the bibliography but **never cite in the body**. The Gibbs/exponential-tilt form, the dual multiplier, and the entropic-risk value function (your Eq. for $V_\beta$) are the canonical KL-DRO ↔ entropic-risk correspondence. Cite Hu & Hong and a DRO survey (e.g. Kuhn et al.) *at* Prop. 1 and Eq. (entropic), and downgrade the rhetorical "it is the unique robust answer, not a modeling convenience" — true, but it is *their* result, not yours.
- **Entropic risk = scaled log-MGF via Donsker–Varadhan** (you cite `donsker1975`): standard.
- **Proposition 2 (Danskin / envelope ⇒ fixed-weight gradient is exact)** is a correct and clean application of Danskin's theorem, and the covariance correction in Remark 2 is right and well-explained. This is good exposition but is a known pattern (it is the same reason the "stop-gradient on importance weights" is exact in entropic-risk DRO).
- **ESS = $N\,e^{-D_2(\hat p\|\hat p^\beta)}$ (Rényi-2)** and the $\chi^2 \le 1$ / ESS = N/2 rule are standard IS diagnostics (Kish; Kong; Agapiou et al. — all cited). The Rényi-2 identity is a nice framing but not new.
- **Non-crossing quantile head via cumulative non-negative (softplus) increments.** This is **prior art**, not "a contribution of independent interest." Incremental/non-decreasing quantile networks that cumulate softplus (or ReLU) increments to guarantee monotonicity are established: see the non-crossing composite quantile DNN line (arXiv:1909.12122), non-decreasing quantile-function networks for distributional RL (arXiv:2105.06696), and recent non-crossing quantile networks (arXiv:2504.08215). Your **median-anchored, outward-cumulating** variant and its gradient-conditioning argument are a real refinement, and applying it to a tabular *foundation model* trained with CRPS is novel in context — but the mechanism itself must be credited.

**Genuinely novel / your real contributions (foreground these):**

1. **Regret-against-a-competitor reward** for prior-fitted networks: the noise floor cancels, and the reward *is* the published benchmark gap. This is the paper's best idea and has no clean precedent in the tabular-FM literature. APT (Wu & Bergman, ICML 2025) uses a GAN-style adversary on *raw* discrimination signal, not regret-vs-reference.
2. **The "post-training collapse" framing** (three freezes ⇒ reweighted SFT with a per-round descent bound). The *organizing observation* that "where the KL lives depends on who owns the variable" (temperature → penalty → constant) is genuinely illuminating and is the paper's strongest expository thread.
3. **The RLHF correspondence table**, including the honest disanalogy (data-side KL as temperature vs. policy-side KL as penalty).
4. **Median-anchored monotone head** as a refinement (see above) — novel as a twist, not as the base mechanism.

> **Action:** rewrite the "Contributions" list so items (1)/(6)/(7) explicitly say "we *apply/refine*" rather than implying first-principles novelty. Reviewers punish over-claiming far more than they punish honest assembly.

---

## 3. Math / logic audit

I checked the propositions and proofs line by line. **No incorrect proofs found.** Issues are about strength of claims and hidden assumptions.

**3.1 Prop. 1 (tilt).** Correct. Strict concavity ⇒ unique maximizer; the $\partial_\beta \mathrm{KL} = \beta\,\mathrm{Var}(g)$ monotonicity is right. *Minor:* the problem is stated with KL $\le \epsilon$; the proof silently assumes the constraint binds (interior $\epsilon$). State that, and note the degenerate $g$ a.s. constant case (you do, good).

**3.2 Prop. 2 (Danskin).** Correct. The SNIS estimator is consistent but **biased at finite $N$** (you say so). Worth one sentence that Prop. 2 is a statement about the *population* tilt at the current $\theta$; the batch estimator inherits SNIS bias $O(1/N)$.

**3.3 ESS Lemma.** Proof correct (monotone because $\partial_\beta \log \mathrm{ESS} = 2(\E_{\hat p^\beta}[g]-\E_{\hat p^{2\beta}}[g])\le0$). **Hidden approximation:** the variance derivation "$\mathrm{Var}=\sigma^2\sum\hat w_i^2$" treats the weights $\hat w_i$ as fixed/independent of the losses $\ell(D_i)$, but $\hat w_i \propto e^{\beta g_i}$ is a deterministic function of the *same* draws. This is the standard Kish heuristic and is fine, but call it a heuristic, not an identity.

**3.4 Lemma (proper rules compose).** Correct; the decomposition $\E[g\mid\cdot]=d_S(F_\theta,G_0)-d_S(F_r,G_0)$ is just the divergence definition with the shared floor cancelled. **But** the anti-collapse claim "(a) on unlearnable data both $d_S\approx0$" deserves scrutiny: $d_S(F,G_0)\approx0$ requires the predictor to have *actually learned the true marginal/noise law* $G_0$, not merely that the data is high-entropy. On a finite context a finite-capacity model and a GBDT need not both reach $d_S\approx0$; the regret is small only if their *divergences from $G_0$ are comparable*. You handle the short-context case (floor context length, ensemble the reference), but the phrasing "the anti-collapse property is exact" (abstract) overstates a result that holds **in conditional expectation, approximately**. Recommend: "approximately zero in expectation," not "exact."

**3.5 Prop. 3 (Cramér adversary ⇒ midpoint ridge).** Algebra verified and correct: the $\int G^2$ terms cancel, the pointwise parabola gives $G^\star=G_0+\eta(1-2F_\theta)$, and the value is $+2\eta\|F_\theta-\tfrac12\|^2$. **However**, this is the weakest section on *substance*: the "adversary" maximizes over **bounded measurable $G$**, dropping the constraint that $G$ be a valid (monotone, $[0,1]$) CDF — Remark `rem:cdf` admits $G^\star$ is not a CDF except for small $\eta$. So the "distributionally robust" framing is mostly decorative: the result is a **ridge regularizer pulling toward the uninformative midpoint $F\equiv\tfrac12$**, i.e. deliberate under-confidence, and you set $\eta=0$ as default. Be honest that Section 8 derives *a regularizer with a robustness interpretation under an unconstrained relaxation*, not a true predictive-law DRO. As written, a sharp reviewer will call it "DRO dressing on an $L^2$ shrinkage penalty."

**3.6 Descent guarantee (Sec. 5.3).** The within-round logic is correct but **thin**. Conditional on the inner loop reducing the tilted loss, regret decreases — this is nearly tautological ("if the loss goes down, the loss goes down"). The real content is Eq. (tiltdom): the tilted regret upper-bounds the prior-average regret (derivative = variance ≥ 0), correct and worth keeping. But:
- There is **no single Lyapunov function across rounds** — each round re-tilts, so "monotone regret-descent guarantee" (abstract) is an over-claim. It is a *per-round* bound on a *moving* objective; you acknowledge the asymmetry in the text but the abstract does not.
- The binding **pointwise-descent assumption** (which LoRA rank can violate) is exactly where a guarantee would matter, and it is assumed, not proven. Reframe as "a conditional monotone-improvement argument," not a "guarantee."

**3.7 The chain inequality (Eq. chain).** Fine, and you correctly note it holds in expectation, not pointwise.

**Net:** the hard mathematics is right. Three abstract-level words — "exact" (anti-collapse), "guarantee" (descent), and the implied novelty of the tilt/head — are the places the writing outruns the theorems.

---

## 4. Literature positioning — gaps

The TabPFN/TabICL/APT framing is accurate and current (TabICL: Qu, Holzmüller, Varoquaux, Le Morvan, ICML 2025; APT: Wu & Bergman, ICML 2025). But the paper situates itself almost entirely against *tabular-FM* work and **ignores three large literatures whose whole subject is "reweight training toward hard examples,"** which is precisely your mechanism. Reviewers from the broader ML community will see these instantly.

**4.1 Boosting / AdaBoost (the most damaging omission).** AdaBoost *is* multiplicative reweighting toward high-loss examples, and its single most famous failure mode is **drifting onto mislabeled/noisy points and overfitting outliers** — *exactly* your "collapse onto unlearnable noise." Your regret reward is, in spirit, a noise-robust reweighting that fixes AdaBoost's pathology by measuring difficulty relative to an achievable floor. There is a whole noise-robust-boosting line (e.g. boosting under label noise, noise-detection AdaBoost). Engaging this both **strengthens your motivation** (your collapse argument has a 25-year pedigree) and **pre-empts** "isn't this just boosting?" One paragraph in Sec. 3.1 contrasting regret-tilt with exponential boosting weights would be high-value.

**4.2 Group-DRO / CVaR / worst-case subpopulation (Sagawa et al.).** Your Prop. 1 is the unstructured-DRO sibling of Group-DRO, and CVaR is the same KL/χ²-ball machinery with a different divergence. The ESS/χ² trust region is conceptually adjacent to the variance-control issues in DRO sample reweighting. Cite Sagawa et al. (Group-DRO) and a CVaR-DRO reference and state the relationship (you reweight *datasets/tasks*, they reweight *groups/examples*; you use KL with a competitor-relative reward).

**4.3 Curriculum / hard-example mining / prioritized replay / learning-to-reweight.** Online hard example mining, focal loss (down-weights easy, up-weights hard — the inverse-sign cousin), prioritized experience replay, and meta-learned sample reweighting (Meta-Weight-Net, "Learning to Reweight") are all the same family. A short related-work paragraph mapping your scheme into this taxonomy (task-level, KL-optimal weights, regret reward, frozen-reward rounds) would locate the contribution precisely.

**4.4 Incremental/non-crossing quantile networks** — see §2; cite at the head section.

**4.5 Self-play / reference refresh** — your open question about refreshing the reference with the improved model is exactly the self-play/expert-iteration loop; one citation would help.

**4.6 Fairness of the APT characterization.** You critique APT as "reward remains raw loss" with "periodic reset to fresh random initialization." From the public description APT is a **GAN-style adversary where the model acts as discriminator and synthetic data agents shift their generating distribution via an adversarial loss** — not obviously a "raw-loss" maximizer, and I could not confirm the "periodic reset" mechanism from the abstract/reviews. **Verify the reset claim against the APT paper (arXiv:2502.04573) and quote the exact mechanism**, or soften to "GAN-style adversaries that can drift toward degenerate regions." Mischaracterizing the closest competitor is the fastest way to draw an angry reviewer (possibly an author).

---

## 5. Writing & structure

The prose is dense but mostly excellent — the "ownership of the variable decides where the KL lives" motif and the "each safeguard appeared at the step where its failure mode did" framing are genuinely good scientific writing. Specific fixes:

**5.1 Typos / grammar (fix before any submission):**
- Abstract and body: one giant abstract paragraph — split into 3.
- Sec. 4.2: "Comparing (game) with (snis),␣␣we have yet to account" — double space.
- Sec. 4.2: "the learner's effective objective is a **so-called** entropic risk measure" — drop "so-called" (it *is* one).
- Sec. 4.2: "This view also **help to formulate**" → "helps determine."
- Remark 2: "**Alowing**" → "Allowing"; "appears through derivative of its normalizer" → "appears through the derivative of its normalizer."
- Sec. 6 head: generally clean.

**5.2 Citation hygiene (will be flagged by any editor):**
- `hu2013kl`, `christiano2017`, `ouyang2022` are in the bibliography but **never `\cite`d in the text**. Either cite them (Hu & Hong at Prop. 1; Christiano/Ouyang at the RLHF correspondence) or remove.
- Bibliography entries `apt2025`, `tabiclv2`, `mitra2025`, `realtabpfn2025`, `ftTFM2025`, `exploringFT2026`, `distregeval2026`, `scoringbench2026`, `cdebench2026` are **missing author names** (title-only). Add authors; title-only entries look like placeholder/AI-generated refs and undermine trust. (I confirmed `distregeval2026` = arXiv:2603.08206 exists; APT = 2502.04573; TabICL = 2502.05564.)
- Double-check the TabICLv2 arXiv id (`2602.11139`) and the three 2026 benchmark ids resolve — verify each loads before submission.

**5.3 Structure:**
- The paper currently has **no experiments** (Sec. 9 is a pre-registered plan). For most venues this caps it at "method/position paper." Either (a) target a venue that accepts that, (b) run at least the headline cell + the no-regression panel before submission, or (c) reframe explicitly as a methods paper and lead with that. The pre-registered design is good and detailed — but a single real result (positive-regret mass shrinks on TabArena-regression without no-regression degradation) would change the paper's class.
- Consider moving Sec. 5 (post-training collapse) earlier, or adding a 1-paragraph "reader's map" after the contributions: many readers will want the *result* (reweighted SFT) before the full general game.
- Add an **algorithm box** with explicit complexity/compute (the "runs on an RTX 3050 / 4GB" angle from your repo is a selling point — surface the compute cost concretely).

---

## 6. Substance / open technical concerns (for your own benefit, not just reviewers)

1. **Dataset-level vs. row-level difficulty.** The tilt reweights *whole datasets*. A dataset can be easy on average but contain a hard region; task-level weights cannot target it. You flag row-level sampling as an open question — good, but a reviewer may see dataset-granularity as a real ceiling on the method's reach. A sentence on why dataset-level is the right unit for prior-fitted nets (the prior samples datasets, not rows) would help.
2. **Reference cost.** Fitting a GBDT *per synthetic dataset, every scoring pass* is not free at pretraining scale. Quantify it; it may dominate the "modest hardware" claim.
3. **ESS = N/2 is a fixed heuristic.** You justify $\chi^2\le1$ as "the standard onset of degeneracy," but $\alpha=\tfrac12$ is still a hand-set knob in a paper whose selling point is "safeguards forced by the formulation, not added by hand." Acknowledge it is a chosen operating point, or sweep it (you do list it implicitly via the grid — make it explicit).
4. **The ridge (Sec. 8) earns its place only if $\eta>0$ helps.** Since the default is $\eta=0$, consider demoting it to an appendix unless the PIT-calibration sweep shows a real robustness/sharpness win. Right now it adds ~2 pages and a proposition for an optional regularizer.
5. **Composition with the "non-proper ordinal CE" fallback.** Good that you exclude it via Lemma (proper) (c) and offer the learning-progress reward. But the learning-progress reward $R=-\Delta_t\ell$ reintroduces a *moving* target and loses the clean competitor-benchmark interpretation — note that trade-off where you introduce it.

---

## 7. Prioritized to-do list

**Must-fix before submission**
1. Fill the experiments section with at least the headline cell + no-regression panel (or reframe as methods paper).
2. Fix novelty claims: credit KL-DRO/entropic-risk (Hu & Hong) at Prop. 1; credit incremental/non-crossing quantile networks at the head; reword contributions (1),(6),(7).
3. Add related work: boosting/AdaBoost-noise, Group-DRO/CVaR, hard-example mining/learning-to-reweight.
4. Verify and correct the APT characterization (reset + "raw loss"); verify all arXiv ids; add missing author names; cite or cut `hu2013kl`/`christiano2017`/`ouyang2022`.
5. Soften over-claims: "exact" anti-collapse → "approximately, in expectation"; "monotone descent guarantee" → "conditional per-round improvement."

**Should-fix**
6. Be candid that Sec. 8 is a midpoint-shrinkage regularizer under an unconstrained (non-CDF) relaxation; consider appendix.
7. Mark ESS heuristic and $\alpha=\tfrac12$ as chosen operating points; flag the Kish fixed-weight approximation.
8. Quantify reference (GBDT) cost and total compute; add an algorithm box.

**Nice-to-have**
9. Split the abstract; fix the listed typos.
10. Add a reader's-map paragraph; consider promoting the post-training result earlier.
11. Discuss dataset- vs row-level granularity as a scope limit.

---

## 8. Sources consulted

- APT — Wu & Bergman, *Zero-shot Meta-learning for Tabular Prediction Tasks with Adversarially Pre-trained Transformer*, ICML 2025. [arXiv:2502.04573](https://arxiv.org/abs/2502.04573) · [OpenReview](https://openreview.net/forum?id=q9lITFNKds)
- TabICL — Qu, Holzmüller, Varoquaux, Le Morvan, ICML 2025. [arXiv:2502.05564](https://arxiv.org/abs/2502.05564) · [code](https://github.com/soda-inria/tabicl)
- KL-DRO ↔ entropic risk / exponential tilt: [Kuhn et al., DRO survey](https://optimization-online.org/wp-content/uploads/2024/11/DRO-1.pdf) · [Hu & Hong, KL-constrained DRO](https://www.researchgate.net/publication/332959998_Kullback-Leibler_Divergence_Constrained_Distributionally_Robust_Optimization)
- Group-DRO / worst-case subpopulation: [Group DRO overview](https://www.emergentmind.com/topics/group-distributionally-robust-optimization) · [DRO-as-importance-reweighting](https://arxiv.org/pdf/2301.09819)
- AdaBoost & label-noise robustness: [Boosting in the presence of label noise](https://arxiv.org/pdf/1309.6818) · [Noise-detection AdaBoost](https://www.sciencedirect.com/science/article/abs/pii/S0031320312002130)
- Non-crossing / incremental quantile networks: [Non-crossing composite quantile DNN (1909.12122)](https://arxiv.org/pdf/1909.12122) · [Non-decreasing quantile-function network (2105.06696)](https://arxiv.org/pdf/2105.06696) · [Deep distributional non-crossing quantile (2504.08215)](https://arxiv.org/pdf/2504.08215)
- CRPS vs cross-entropy / proper scoring for regression: [A CRPS Loss for Deep Probabilistic Regression](https://www.researchgate.net/publication/386081409_A_CRPS_Loss_for_Deep_Probabilistic_Regression) · [Distributional regression with tabular FMs via proper scoring rules (2603.08206)](https://arxiv.org/pdf/2603.08206)
