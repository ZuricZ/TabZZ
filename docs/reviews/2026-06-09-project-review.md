# TabZZ Project Review — Story, Maths, Architecture, Roadmap

**Date:** 2026-06-09
**Inputs:** `tab_gan_v2.tex`, `2026-06-04-tabzz-design.md`, Cowork sessions (Cramér/CRPS-DRO dual; feature symmetry breaking), repo state (D1 complete, 49/49 tests), June-2026 literature scan.

---

## 1. Verdict

The project is in good shape and the post-training pivot is the right call — it is what turns four loosely related improvements into one paper. The strongest possible framing:

> **Adversarial post-training for tabular foundation models.** Take the released TabICL v2 checkpoint and post-train it with (i) a DRO-derived tilted prior that concentrates synthetic data where the checkpoint loses to a strong reference, (ii) a robust proper-scoring-rule loss (ridge-augmented CRPS) with a non-crossing head, and (iii) LoRA adapters as the parameter-space trust region. Three nested robustness budgets, one objective, no real data needed for training.

This is "RLHF for tabular foundation models": frozen reference checkpoint, reward = regret against a benchmark, KL-anchored exploration, low-rank policy update. That analogy is not decoration — every piece maps (§3.2), and post-training *resolves* the moving-baseline subtlety that is currently the weakest point of `tab_gan_v2.tex` (§5.3).

The architecture ideas (Haar column tags, MLA) are real but belong to a **second, pretraining-scale paper**. They cannot be applied to a released checkpoint, their expected gains are smaller, and TabICL v2 has already partially addressed the column-collapse problem (§4.4). Don't let them dilute paper 1.

One honest warning up front: **D2 as originally scoped ("pinball → CRPS") is nearly a no-op against TabICL v2**, which already trains with pinball loss on 999 quantile levels — a fine quadrature of CRPS, since $\mathrm{CRPS} = 2\int_0^1 \mathrm{pinball}_\tau\, d\tau$. The surviving D2 contributions are the monotone head (v2 still crosses), the Cramér-DRO ridge (new), and the proper-scoring composition theorem with D1 (new). Pitch D2 accordingly.

---

## 2. Literature position (June 2026)

What changed since the design spec, and what it means:

**Direct prior art for D1 — APT (ICML 2025).** "Zero-shot Meta-learning with Adversarially Pre-trained Transformer" pretrains a PFN against synthetic data agents that shift their generating distribution to challenge the model. This is the closest existing work and *must* be cited and differentiated. Your differentiators are real: (a) APT is GAN-style and heuristic, you *derive* the tilt as the unique KL-DRO optimum; (b) APT has no excess-loss reward, so no principled defense against noise-floor collapse; (c) APT is classification pretraining from scratch, you do regression post-training of a SOTA checkpoint; (d) your KL anchor gives a single interpretable knob ($\beta \leftrightarrow \epsilon$). The framing should be "we give the theory APT lacks, and apply it where it's cheap: post-training."

**Post-training of tabular FMs is an active, open niche.** Real-TabPFN does continued pretraining on *real* data; Mitra curates prior *mixtures* + fine-tuning; two 2025–26 papers study per-dataset fine-tuning of TabPFN/TabDPT and find LoRA effective and stable (full FT sometimes better for TabPFN v2, sometimes degrading calibration). Nobody does **adversarial synthetic post-training against the model's own regret**. That square is empty.

**Evaluation tailwind.** Multiple 2026 benchmarks (distributional regression with proper scoring rules; ScoringBench; conditional density estimation benchmarks) evaluate tabular FMs by CRPS/NLL and explicitly flag TabICL v2's quantile crossing. The community has built your measuring instruments for you.

**TabICL v2 specifics that affect the plan:** 999-quantile pinball head with analytic tail extrapolation (≈ CRPS quadrature); multiple column groupings to disrupt same-marginal representation collapse (partially pre-empts the Haar-tag motivation); scalable softmax; Muon optimizer; random-DAG prior with eight function classes.

---

## 3. The story: three trust regions, one objective

### 3.1 The unified objective

Let $\theta_0$ be the released TabICL v2 checkpoint and $\theta = \theta_0 + B A$ a LoRA-adapted model (rank $r$, adapters on the ICL-stage attention and the head). The paper's single display:

$$
\min_{\substack{\theta = \theta_0 + BA \\ \mathrm{rank}\, r}}\;
\underbrace{\sup_{\tilde p:\, \mathrm{KL}(\tilde p \| p_{\phi_0}) \le \epsilon}}_{\text{dataset adversary}}\;
\mathbb{E}_{D \sim \tilde p}\;
\underbrace{\sup_{F:\, d_C^2(F, F_0(\cdot|D)) \le \eta'}}_{\text{predictive adversary}}\;
\mathbb{E}_{Y \sim F}\big[\mathrm{CRPS}(Q_\theta(\cdot|D), Y)\big]
$$

Each $\sup$ collapses in closed form, in order:

1. **Inner (Cramér ball over the predictive law).** From the Cramér-DRO session: the adversary's optimum is the confidence attack $F^\star = F_0 + \eta - 2\eta Q_\theta$, and the sup collapses to **ridge-augmented CRPS**
$$
\ell_\theta(D) = \mathrm{CRPS}(Q_\theta, y) + 2\eta \big\| Q_\theta - \tfrac{1}{2} \big\|_{L^2}^2 .
$$
2. **Outer (KL ball over the dataset law).** By Proposition 1 of `tab_gan_v2.tex`, the worst-case $\tilde p$ is the exponential tilt $\tilde p^\beta \propto p_{\phi_0} \exp(\beta\, g(D))$, estimated by the SNIS softmax over the minibatch, with reward $g$ as in §3.2.
3. **Parameter space (implicit).** LoRA restricts the update to a rank-$r$ subspace of $\Delta\theta$ — a *structural* trust region around $\theta_0$ playing the same role for the model that the KL ball plays for the prior. Optionally made explicit with a distillation anchor (§5.4).

The §4.2 argument from the Cramér session carries over verbatim and is worth a subsection in the paper: **KL outside because dataset atoms are unordered** (entropy is the Bregman generator invariant under relabeling); **Cramér inside because $y$ is ordered** and the predictive object is a CDF (squared $L^2$ is the generator invariant under $y$-translation). The divergences are forced by the symmetries of their levels, not chosen.

### 3.2 Why post-training makes the theory *cleaner*, not just cheaper

This is the part I'd emphasize hardest, because it converts a compute necessity into a theoretical advantage.

**The moving-baseline problem dissolves.** In the pretraining version, the reward $g_\theta = \ell_\theta - \ell^\star$ changes every model step, and if $\ell^\star = \ell^{\mathrm{Bayes}}_\phi$ it also moves with the prior — Remark 1 (moving target) and Open Question 4 (saddle stability) in the tex. In post-training, define the reward **against the frozen checkpoint**:

$$
g_0(D) = \ell_{\theta_0}(D) - \ell^{\mathrm{ref}}(D),
$$

where $\ell^{\mathrm{ref}}$ is a strong reference (GBDT ensemble fit on $D_{\mathrm{train}}$, or $\ell^{\mathrm{orc}}$ from the known SCM). $g_0$ is a **fixed function of $D$**, computed once per round, never differentiated through. The saddle point degenerates into a sequence of well-posed minimizations: tilt with $g_0$ → fine-tune $\theta$ → (optionally) refresh $\theta_0 \leftarrow \theta$ and re-tilt. Each round is plain supervised learning on a fixed reweighted distribution. Two-timescale anxiety, gone. The covariance term of Eq. (12), gone (weights are constants w.r.t. $\theta$ by construction). This should *replace* Remark 1 in the writeup, not be appended to it.

**The RLHF map** (one paragraph in the paper, very legible to reviewers):

| RLHF | This work |
|---|---|
| frozen reference policy $\pi_{\mathrm{ref}}$ | checkpoint $\theta_0$ |
| reward model | regret $g_0 = \ell_{\theta_0} - \ell^{\mathrm{ref}}$ |
| KL$(\pi \| \pi_{\mathrm{ref}})$ penalty | KL$(\tilde p \| p_{\phi_0})$ on the data law + LoRA rank on parameters |
| prompt distribution | synthetic prior $p_{\phi_0}$ |
| PPO/GRPO update | SNIS-reweighted supervised step |

**The reward is the headline metric.** With $\ell^{\mathrm{ref}}$ = GBDT, the tilt concentrates training exactly on datasets where the foundation model currently loses to trees — and "FM vs GBDT" is *the* contested question in the tabular literature. Training against the competitive metric, then reporting it, is a self-recommending story. Keep the `tab_gan_v2.tex` caveat: the reference must be near-optimal on noise or it manufactures spurious regret; mitigate with the OracleBaseline as a sanity check where $\psi$ is known.

### 3.3 What "beating SOTA" means here, concretely

The claim to target: **TabZZ-post-trained TabICL v2 beats vanilla TabICL v2 on regression** (CRPS/NLL primary, RMSE secondary) on TabArena-regression and the 2026 proper-scoring benchmarks, with the largest gains on the tilted region (datasets where v2 loses to GBDTs), **without regressing elsewhere** (the forgetting check, §5.4). Zero quantile crossing by construction. That is a falsifiable, reviewer-friendly claim that does not require winning every column of every benchmark.

---

## 4. Assessment of each proposed improvement

### 4.1 D1 — adversarial tilted prior. **Keep; now the engine of the paper.**

The theory chain (DRO → tilt → SNIS → REINFORCE) is sound and the collapse safeguards are genuine. Three upgrades:

- **Bind $\beta$ by effective sample size, not by solving the DV equation.** In practice choose $\beta$ per batch so that $\mathrm{ESS} = 1 / \sum_i \hat w_i^2 = \alpha N$ (e.g. $\alpha = 0.5$). Monotone in $\beta$, solved by bisection in microseconds, directly controls SNIS variance, and inherits the KL interpretation since ESS $\approx N e^{-\mathrm{KL}}$ to second order ($\log \mathrm{ESS}/N \approx -\mathrm{KL}_2(\tilde p \| p)$, the Rényi-2 version). One sentence in the paper, large practical payoff.
- **REINFORCE prior-shaping (Eq. 13–15) is optional for paper 1.** SNIS reweighting alone realizes the tilt; pushing it into $\phi$ reduces weight variance but adds the score-availability problem (Open Q3) and instability risk. Make shaping an ablation, not a dependency. (The `learnable_hp_prior` work already in the repo slots here.)
- **Anneal the budget.** Start $\epsilon$ small, grow it as regret shrinks — a curriculum on the curriculum. Free to implement given the ESS controller.

### 4.2 D2 — CRPS / Cramér-DRO loss. **Keep, but re-pitch (the honest version is stronger).**

Since v2's 999-level pinball is already a CRPS quadrature, the contribution is not "use CRPS." It is:

1. **Non-crossing head** (softplus-increment cumulative parameterization): v2 demonstrably crosses (flagged by independent 2026 benchmarks — quotable), your head makes crossing *impossible*, and CRPS is computable in closed form from the monotone quantile vector. Structural fix + objective live in the same parameterization.
2. **The Cramér-DRO ridge** $2\eta\|Q_\theta - \tfrac12\|^2$: new, derived (not a regularizer pulled from a hat), and the right interpretation is a **robustness–sharpness dial**. Caution: the ridge literally pulls the CDF toward the uninformative $Q \equiv \tfrac12$, i.e. it buys robustness with underconfidence. Keep $\eta$ small, report calibration (PIT histograms) across $\eta$, and present $\eta = 0$ as the default with the ridge as the robust variant. If reviewers see only "CRPS + shrink to uniform" without the dual derivation and the calibration sweep, they will call it underconfidence; pre-empt that.
3. **The composition theorem**: D1 ∘ D2 is valid iff the loss is strictly proper; CRPS qualifies with the Bregman divergence taken in $L^2$ over CDFs (Gneiting–Raftery: $\mathbb{E}_{Y \sim G}\mathrm{CRPS}(F, Y) = d_C^2(F, G) + \int G(1-G)$, so excess CRPS $= d_C^2(F, G) \ge 0$ — the anti-collapse argument survives with $\mathrm{KL} \to d_C^2$). State it as a lemma; it is the glue of the paper. Drop heuristic ordinal CE from the headline grid (it is improper; relegate to appendix or cut).

### 4.3 LoRA. **Keep; well-supported and load-bearing.**

The 2025–26 fine-tuning literature supports LoRA on tabular FMs (stable, 3–10% of parameters, most of full-FT's gains), with the caveat that full FT sometimes wins for TabPFN v2. So: LoRA as the main configuration (it *is* your parameter trust region and your 4 GB-VRAM enabler), with full-FT-of-last-blocks as one ablation row on cloud. Placement: ICL-stage attention (QKV + output proj) + the head; freeze the column embedder and row-interaction stage first (they encode dataset-agnostic featurization that the tilt shouldn't perturb) — then ablate unfreezing them. Report a rank sweep $r \in \{4, 16, 64\}$; rank doubles as the explicit knob of the third trust region, which is a nice plot ($\Delta$CRPS vs $r$ vs forgetting).

### 4.4 Column embedding (RoPE → Haar tags). **Good idea, wrong paper.**

The analysis from the symmetry-breaking session stands: RoPE imposes a spurious 1D order on an unordered axis, and Haar-random $R_j \sim \mathrm{Haar}(SO(h))$ tags give $R_j^\top R_{j'} \sim$ Haar (no offset structure) while preserving within-column attention exactly. But: (a) it requires pretraining — a checkpoint's weights co-adapted to RoPE will not survive a tag swap; (b) v2's multi-column-grouping already attacks same-marginal collapse, so the marginal gain must be measured against that mitigation, and the realistic estimate from the session (1–5%, edge regimes) predates it; (c) `col_feature_group=False` constraint in this repo means your local ablations run without v2's mitigation — fine for a controlled comparison, but say so. Verdict: **paper 2**, demonstrated at small scale (reduced `embed_dim`, from-scratch tiny pretrains) as "what to change in the next pretraining run."

### 4.5 MLA. **Defensible, but the weakest fit — paper 2 at most.**

MLA's published wins are inference-side KV-cache compression (≈9× vs MHA) at parity accuracy — an **efficiency** contribution. For TabICL the relevant axis is the ICL stage attending over up to ~500K rows, where KV compression genuinely matters; the row-interaction stage (attention over columns) gains little. Two cautions: (a) accuracy-parity-at-lower-memory is a different paper than "beats SOTA accuracy" — don't put it in paper 1's critical path; (b) MLA's decoupled-RoPE machinery interacts nontrivially with any per-column rotation tags (Haar), so if both go into paper 2, the interplay needs its own ablation. There is also 2025–26 work retrofitting MLA into pretrained transformers (e.g. economical-inference conversions, CARE-style decompositions) — if that matures, MLA could re-enter as a *post-hoc* conversion, but that's speculative; don't plan on it.

---

## 5. Maths: corrections, sharpenings, additions

### 5.1 What's already right

Proposition 1 (tilt as unique KL-DRO maximizer) and its proof are correct; the DV dual (Eq. 8), the SNIS estimator (Eq. 11), and the covariance-term derivation (Eq. 12) check out, including $\nabla_\theta g = \nabla_\theta \ell_\theta$ under a $\theta$-independent baseline. The strictly-proper composition condition in the design spec (§10) is exactly the right generalization.

### 5.2 Replace Remark 1 with the frozen-reference round structure

Formalize post-training as rounds $k = 0, 1, \dots$:

$$
g_k(D) = \ell_{\theta_k}(D) - \ell^{\mathrm{ref}}(D), \qquad
\tilde p_k \propto p_{\phi_0} e^{\beta_k g_k}, \qquad
\theta_{k+1} = \arg\min_\theta\; \mathbb{E}_{D \sim \tilde p_k}\big[\ell_\theta(D)\big] \;\; (\text{SNIS, LoRA-constrained}).
$$

Within a round, $g_k$ is fixed ⇒ weights are constants ⇒ no covariance term, no two-timescale condition. Convergence claim available: if each round decreases $\mathbb{E}_{\tilde p_k}[\ell_\theta]$ and $\ell^{\mathrm{ref}}$ is fixed, $\max(0, g_k)$-mass decreases monotonically on the reachable support — a clean "regret descent" lemma replacing the GAN-style equilibrium talk. This is a *stronger and simpler* result than what the tex currently gestures at, and it's only available because of the post-training framing.

### 5.3 State the ESS↔KL binding as a lemma

For SNIS weights at inverse temperature $\beta$: $\log\frac{N}{\mathrm{ESS}(\beta)} = \mathrm{KL}_2(\hat{\tilde p}^\beta \,\|\, \hat p)$ (Rényi-2 divergence of the empirical tilt from the empirical prior). Choosing $\beta$ by ESS target is therefore choosing the trust-region radius in the Rényi-2 metric — same family, computable, variance-controlling. One lemma, kills Open Question "how to set $\beta$" and the DV root-find in one move.

### 5.4 Add the forgetting anchor (currently missing entirely)

Tilted post-training risks degrading the checkpoint on the prior's bulk (the RLHF "reward hacking / drift" analogue). Add a distillation term on un-tilted data:

$$
\min_\theta\; \mathbb{E}_{\tilde p_k}[\ell_\theta] \;+\; \gamma\, \mathbb{E}_{D \sim p_{\phi_0}}\Big[ d_C^2\big(Q_\theta(\cdot|D),\, Q_{\theta_0}(\cdot|D)\big) \Big].
$$

Using the **Cramér distance to the checkpoint's own predictive** keeps the geometry consistent with the inner level (and is trivially computable from two quantile vectors). This is the explicit version of the parameter trust region that LoRA imposes structurally — present them as soft and hard versions of the same budget. Evaluation must include a "no-regression" panel: performance on a uniform $p_{\phi_0}$ holdout and on the benchmark's easy half.

### 5.5 Small fixes to `tab_gan_v2.tex`

- Eq. (4) chain: $\ell^{\mathrm{orc}} \le \ell^{\mathrm{Bayes}}$ holds **in expectation over $D$** (Jensen / data-processing), not pointwise per dataset — a realized $y_{\mathrm{test}}$ can be likelier under the PPD than under the true $\psi_D$. Add "in expectation" or switch the display to expected losses.
- §Competing-model baselines: with $\ell^{\mathrm{ref}}$ a GBDT, $g$ can be negative; the tilt handles it, but note that SNIS softmax is *shift-invariant*, so only relative regret matters within a batch — worth one line, since it means the GBDT's overall calibration level cancels.
- Cite APT in Motivation and delimit (heuristic adversary vs derived tilt; classification pretraining vs regression post-training).

---

## 6. One paper or two?

**Two — and the split is clean.**

**Paper 1 (now): "Adversarial Post-Training of Tabular Foundation Models."** D1 + D2 + LoRA under the three-trust-region objective of §3.1. Theory: tilt proposition, Cramér-DRO ridge, composition lemma, regret-descent lemma, ESS lemma. Experiments: TabICL v2 checkpoint, synthetic post-training only, evaluated on TabArena-regression + 2026 proper-scoring benchmarks. Feasible on your compute (LoRA on 4 GB locally for tiny configs; one or two H100 runs for the headline numbers). Novelty box checked: APT lacks the theory and the post-training setting; the fine-tuning papers lack the adversarial prior; nobody has the Cramér-DRO loss. **This is enough for a strong paper on its own.**

**Paper 2 (later): "Architecture for the next pretraining run"** — Haar column tags (vs RoPE *and* vs v2's multi-groupings), MLA in the ICL stage, small-scale from-scratch ablations + one scaled run. Honest gate: paper 2 is only viable if the small-scale ablations show a consistent ≥2-ish% effect; otherwise fold the Haar result into paper 1's appendix as a negative/neutral finding and drop MLA.

Sequencing bonus: paper 1's post-training pipeline becomes paper 2's evaluation harness (post-train both architectures, compare).

---

## 7. Experimental plan (paper 1)

**Baselines:** vanilla TabICL v2; TabPFN v2.5 (whatever is current); GBDT ensemble (XGBoost/LightGBM/CatBoost, tuned); v2 + uniform (non-tilted) continued training at matched compute — **this last one is the ablation that proves the tilt matters and reviewers will demand it.**

**Grid (powers of the existing seams):**

| Axis | Values |
|---|---|
| Prior | uniform $p_{\phi_0}$ / SNIS tilt / tilt + REINFORCE shaping |
| Reward | $g_0$ vs GBDT / OracleBaseline / ProgressBaseline |
| Loss | v2 pinball (control) / CRPS + monotone head / + ridge ($\eta$ sweep) |
| Update | LoRA $r \in \{4,16,64\}$ / full FT last block |
| Anchor | $\gamma = 0$ / $\gamma > 0$ distillation |

**Metrics:** CRPS, NLL, RMSE; quantile-crossing rate (≡ 0 for the monotone head, nonzero for v2 — free win); PIT calibration; regret-vs-GBDT histogram before/after (the money plot: mass moving from positive regret toward 0); no-regression panel (§5.4).

**Compute tiers:** local 3050 Ti = `ModelConfig.tiny()` mechanism tests + tilt diagnostics (ESS traces, weight histograms); single H100 = LoRA post-training of the real checkpoint (hours, not days — this is the point of post-training); reserve multi-run budget for seeds (≥3) on the headline config.

**Risks → mitigations:** tilt finds prior bugs instead of model weaknesses (inspect top-weighted datasets early — this is Open Q2 and also a *feature*: free diagnostics section); GBDT reference noisy on tiny contexts (floor $n_{\mathrm{train}}$, ensemble the reference); ridge underconfidence (calibration sweep, default $\eta=0$); LoRA insufficient where regret lives in the frozen embedder (the unfreeze ablation covers it).

---

## 8. Immediate next steps in the repo

1. Add `RegretBaseline` (GBDT reference) to `priors/baselines.py` — it's option (iii) in the tex, currently unimplemented; it is the paper-1 default reward.
2. Implement the round structure of §5.2 in `training/scheme.py` (frozen $g_k$ per round) — simplifies, doesn't complicate, the existing alternation.
3. ESS-targeted $\beta$ controller in `priors/tilt.py` (replace/augment the DV solve), with a test pinning $\mathrm{ESS}(\beta^\star) = \alpha N$.
4. D2: `losses/crps.py` + `monotone_head.py` per the design spec, plus the ridge term behind an `eta` config; wire the `ScoringRule` protocol now rather than at the end — the composition lemma is paper-1 theory, so the code seam should exist from the start.
5. LoRA: adapter injection in `adapters/tabicl_model.py` (ICL-stage QKV + head), config in `config/base.py`.
6. Distillation anchor (§5.4) in `training/loop.py` as a hook (Decorator, consistent with `reweight.py`).
7. `tab_gan_v2.tex`: APT citation + delimitation; Eq. (4) "in expectation" fix; replace Remark 1 with the round structure; add ESS lemma. Then merge with the Cramér-DRO note into the paper-1 skeleton.

---

## 9. Key references surfaced in the scan

- APT — adversarial pretraining for tabular, ICML 2025: arxiv.org/abs/2502.04573 (closest prior art to D1)
- TabICL v2: arxiv.org/abs/2602.11139 (999-quantile pinball, multi-groupings, Muon)
- On Finetuning Tabular Foundation Models: arxiv.org/abs/2506.08982 (LoRA effective; full-FT nuances)
- Exploring Fine-Tuning for TFMs: arxiv.org/abs/2601.09654
- Real-TabPFN — continued pretraining with real data: arxiv.org/abs/2507.03971
- Mitra — mixed synthetic priors: arxiv.org/abs/2510.21204
- Distributional regression with TFMs / proper scoring evaluation: arxiv.org/abs/2603.08206; ScoringBench: arxiv.org/abs/2603.29928; CDE benchmark: arxiv.org/abs/2603.26611 (all flag v2 quantile crossing — evaluation allies)
- MLA conversions of pretrained transformers: arxiv.org/abs/2502.14837; CARE: arxiv.org/abs/2603.17946
