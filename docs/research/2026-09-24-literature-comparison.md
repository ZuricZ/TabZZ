# Literature comparison — does prior work invalidate or already cover TabZZ D1?

Date: 2026-09-24. Every paper below was checked against its arXiv or proceedings page on this
date. Numbers marked *(reported)* are taken from the paper's HTML, as summarized by a fetch
tool, and have not been re-derived. Check them against the PDF before quoting them in the paper.

**Updated 2026-09-29.** Added RTFM (§0), which already publishes the core D1 mechanism. The TL;DR,
the APT and PAIRED entries, the novelty statement, the coverage table and the repositioning are
revised to match. The 2026-09-24 sweep missed RTFM even though it predates this repo.

## TL;DR

- **Revised 2026-09-29: the core D1 mechanism is already published, by RTFM** (Peroni, Le, Sheinin,
  [arXiv:2512.03307](https://arxiv.org/abs/2512.03307), 2 Dec 2025, AAAI 2026 workshop; see §0).
  - RTFM reshapes the SCM prior's hyperparameter distribution toward high regret against strong
    baselines (best of XGBoost, CatBoost, RF, LR, MLP). It uses a softmax (exponential) tilt under an
    entropy constraint and post-trains a released TFM (TabPFN v2) on synthetic data only.
  - The 2026-09-24 claim "no prior work tilts or reshapes a PFN prior with regret against a
    reference, under a KL/ESS trust region" was **false** and is withdrawn.
  - **PAIRED (NeurIPS 2020)** already uses regret as the adversary's reward, with the same
    "avoid unsolvable tasks" argument. **Graves et al. 2017** already uses a bandit over task families.
  - What remains is narrower: regression with CRPS and an oracle reference, a tilt anchored to the
    original prior (RTFM's is not), tilting below the settings level, tree SCMs, TabICL v2.
    See the revised novelty statement below.
  - Searches are never exhaustive; re-run them before submission.
- **Three of our claims are narrowed or undercut:**
  1. **APT already shows that adversarial prior training works, including for regression.**
     It also attributes its gain to *diversity* more than *hardness*. Our "APT is heuristic"
     framing still holds. But our main argument against APT, that regret avoids collapse onto
     degenerate data, is **contradicted by our own runs**: the implementation *rewards*
     degenerate data (see audit finding 6).
  2. **The paper says "what is missing is post-training by the model builder".** Real-TabPFN
     and Real-TabPFN-2.5 are exactly that: a builder-run continued-pretraining phase on a released
     checkpoint. What remains novel is only the *targeting* (tilt by regret), not the post-training phase.
  3. **Direction 2 ("regret → add generator families") is partly pre-empted.** O'Prior (stress module:
     temporal drift, covariate shift, latent confounding) and Mitra (tree priors that complement
     the SCM) already add the families our regret diagnostic points at.
- **The literature explains our failure mode.** Real-TabPFN's recipe differs from ours in exactly the
  ways our audit flagged. Byrd & Lipton predict that dataset weights fade in over-parameterized nets.
  Arnold et al. find hard mining no better than sampling uniformly over difficulty.
- **There is also a factual error in the paper.** `adversarial-post-training.tex:108` cites
  `mitra2025` as continued pretraining on curated real data. Mitra is a mixture of *synthetic*
  priors. Fix the citation.

## Per-paper comparison

### 0. RTFM: Peroni, Le, Sheinin, *Robust Tabular Foundation Models*, AAAI 2026 workshop *Shaping Responsible Synthetic Data in the Era of Foundation Models*, [arXiv:2512.03307](https://arxiv.org/abs/2512.03307) (v1, 2 Dec 2025)

Added 2026-09-29. **The closest prior work. It already publishes the core D1 mechanism.**

- **What it does.**
  - Parameterizes the MLP-SCM generator by a settings vector θ: mean hidden size, layers, number of
    inputs, activation, number of features, number of classes, categorical ratio, ordered
    categorical ratio, missing ratio, input distribution.
  - Defines the optimality gap of a setting as the TFM's loss minus the best baseline's loss:
    δ̂_θ(W) = E_{D∼p(·|θ)}[ℓ_W(D) − min_i ℓ_{f_i}(D)], with f_i ∈ {XGBoost, CatBoost, RF, LR, MLP}.
    The baselines cannot beat the Bayes predictor, so this is a lower bound on the true gap.
  - Solves min_W max_{Q: H(Q) ≥ H_min} E_{θ∼Q}[δ_θ(W)]. The inner solution is q_i ∝ exp(η·δ̂_{θ_i}),
    with η found by bisection so that H(Q) = c·log n_trials (their Proposition 1).
  - Alternates two stages. First, TPE (Optuna) proposes 100 settings, each scored on 20 datasets.
    Second, 3,000 fine-tuning steps (batch 64) on settings drawn from Q. 30 rounds, about 90k
    extra datasets in total.
  - After 5 rounds the original TabPFN is added to the baseline set, to limit forgetting.
- **Results *(reported)*.** TabPFN v2 classifier. TabArena mean normalized AUC 0.903 → 0.930;
  TabPertNet 0.748 → 0.817 ("up to 6%"). Classification only, MLP SCMs only. Regression and tree
  SCMs are listed as future work.
- **Overlap.** Very high:
  - regret against a reference as the adversary's reward;
  - an exponential tilt over generator settings with an entropy constraint;
  - gradient-free search over settings;
  - post-training a released TFM on synthetic data only.

  Our proposed headline, "an adaptive, regret-driven mixture over prior families", is what RTFM
  does at the level of settings.
- **Differences that remain.**
  1. **Anchor.** RTFM's constraint is H(Q) = log n − KL(Q ‖ uniform over the TPE trials). The
     trials are themselves selected for a high gap, so Q is not tied to the original prior, and the
     model trains on the shaped prior directly. Our tilt is KL-anchored to p₀, which keeps a fixed,
     reportable target q ∝ p₀·e^{βg}. Their need to add the original model as a baseline is
     consistent with drift away from p₀. Anchored vs unanchored is a testable comparison that
     RTFM does not run.
  2. **Reference.** RTFM uses the best of several baselines; we use the cause-conditional oracle.
     On its own prior the released TabICL v2 beats CatBoost almost everywhere (oracle-tilt design
     §1), so a baseline gap carries little in-prior signal for us. RTFM partly avoids this by
     searching wide ranges. The oracle has its own problems: clamp bias and the causal
     information gap (oracle-tilt design §7).
  3. **Task and loss.** Regression with CRPS, where oracle regret targets miscalibrated predictive
     uncertainty. RTFM is classification with cross-entropy.
  4. **Granularity and scope.** RTFM tilts only over settings. We also tilt per dataset (running
     normalizer), and could tilt per SCM instance (replay). We include tree SCMs, and the base
     model is TabICL v2.
- **What it changes for us.**
  - Cite RTFM as the direct precedent, and write every novelty claim relative to it.
  - An **RTFM arm on TabICL v2 regression** becomes a required baseline at matched compute:
    baseline-gap reward, TPE, softmax over settings, no anchor.
  - The strongest remaining angles are empirical and methodological, not a new mechanism:
    - anchored vs unanchored tilting;
    - whether regret variance lives between settings at all (the settings / instance / draw
      variance split), which decides when any RTFM-style method can work;
    - regression calibration.

### 1. APT: Wu & Bergman, *Zero-shot Meta-learning for Tabular Prediction Tasks with Adversarially Pre-trained Transformer*, ICML 2025 — [arXiv:2502.04573](https://arxiv.org/abs/2502.04573)

- **What it does.** A fraction of the generators are data agents that do **gradient ascent on the
  meta-learner's loss**, and the learner descends it. The paper says "we reset the adversarial data
  agents every N_e epochs to avoid such convergence", roughly 2,000 gradient steps between resets.
  The convergence it wants to avoid is a stalemate where x and y are uncorrelated.
  It covers classification and regression.
- **Results *(reported)*.**
  - Classification AUC: 0.921 vs TabPFN's 0.913.
  - Small-regression MSE: 0.344 vs 0.412, with 8.2 wins vs 3.8.
  - The agents' data had *stronger* signal than the ordinary generators (x–y correlation 0.311 vs 0.268).
  - It was also much more diverse (KL 0.81 vs 0.13 against an ordinary set).
  - The authors credit the gain to the agents "enriching" the generating distribution.
- **Overlap.** High. This is the closest prior work to the adversarial from-scratch setting
  (D1 with φ-reshaping).
- **What it changes for us.**
  - Our paper's description of APT (tex:305-319) is **accurate**: raw-loss ascent plus resets.
  - Our claimed advantage is that "pure noise carries near-zero regret, so the adversary never
    prefers it". That claim is theoretical. Empirically, our φ drifted to constant or NaN targets,
    because the reference is near-perfect on degenerate data, which makes regret *positive* there.
    We need to fix that and show it before we can claim an advantage over APT.
  - APT's evidence that the gain comes from **diversity** argues against our thesis that
    **hardness** is the right target. This is a key open question for the paper.
  - APT's baseline is TabPFN v1 and its regression setting is small data. A released
    **v2-class** model is a much stronger baseline, and RTFM (§0) has since beaten one
    (TabPFN v2, classification). The gap is closed for classification and open only for regression.

### 2. Real-TabPFN: Garg, Ali, Hollmann, Purucker, Müller, Hutter — [arXiv:2507.03971](https://arxiv.org/abs/2507.03971)

- **What it does.** Continued pretraining of TabPFNv2 on a small curated set of large real datasets.
  - Full fine-tuning, not adapters.
  - **lr 3e-7**, AdamW, warm-up plus cosine schedule.
  - **20k steps at batch size 1** (one dataset per step).
  - **L2-SP regularizer** (α=0.003) toward the starting weights "to mitigate catastrophic forgetting".
  - Each step uses a 60/40 context/query split with rows subsampled.
  - Real data only (no synthetic mixing), and **classification only**.
- **Result.** Substantial gains on 29 AutoML Benchmark classification datasets. Real-TabPFN-2.5
  ([arXiv:2511.08667](https://arxiv.org/html/2511.08667v2)) does the same with 43 curated
  datasets and ships a regression variant.
- **Overlap.** It covers "post-train a released checkpoint on real data". It does **not** cover
  targeted or tilted post-training, and it does not publish a regression result for TabICL.
- **What it changes for us.** It is the recipe we should have copied for the uniform arm:
  - **lr:** ours is 1e-4, about 300× higher.
  - **Fresh data each step:** theirs draws a new dataset every step; ours reuses one batch for 100 steps.
  - **Anchor:** theirs uses L2-SP; ours has γ=0 and the anchor is unimplemented.
  - **Which weights train:** theirs is full fine-tuning; our "LoRA" leaves 11.5M base weights trainable.

  This strongly supports the view that our 0.256→0.43 degradation comes from the recipe, not from post-training as such.
  **The uniform arm of our post-training must reproduce a Real-TabPFN-style gain before the tilt can be tested.**

### 3. Mitra: Zhang et al. (Amazon), NeurIPS 2025 — [arXiv:2510.21204](https://arxiv.org/abs/2510.21204)

- **What it does.**
  - Builds a *generalizability matrix* by pretraining one model per candidate prior and cross-evaluating.
  - Selects priors for diversity (a low diagonal entry) and distinctiveness (low off-diagonal
    entries), and uses **fixed** mixture weights (50% SCM, 50% tree-based priors).
  - The authors choose tree priors because "TFMs pretrained with data from SCMs do not always
    generalize well to all types of data generated from TBPs".
  - SOTA on TabRepo regression *(reported)*.
  - No adversarial or hardness sampling.
- **Overlap.** Medium. Mitra picks the prior offline and statically, using cross-prior generalization.
  We pick it online and adaptively, using regret.
- **What it changes for us.** Our finding that "only the tree-SCM, large-n sliver has positive
  regret" is a rediscovery of Mitra's motivation for tree priors. This helps as validation of our
  regret diagnostic, but a reviewer will say "Mitra already knew this". A tilt that only rediscovers
  "add tree priors" is not a contribution. It has to find something a static mixture misses.

### 4. O'Prior / Shaping the Prior: Bouadi et al. — [arXiv:2605.18971](https://arxiv.org/abs/2605.18971)

- **What it does.** Holds architecture, optimizer and compute fixed and varies only the prior. It has four components:
  - a hierarchical SCM;
  - a realism engine;
  - a **stress module**, covering latent confounding, spurious support predictors, covariate
    shift and temporal/seasonal drift;
  - a **fixed-schedule** curriculum from LOW to HARD realism. The authors say:
    "Curriculum is a schedule-dependent design choice rather than a uniformly superior strategy."

  It does **not** adapt to the model's loss or to a reference, and it does not cite APT, DRO or
  regret. Regression targets are generated. Reported classification gains over TabICL-v2 are
  large (TabArena AUC 0.791 → 0.819–0.834 *(reported)*; verify these numbers).
- **Overlap.**
  - **High for Direction 2.** Our regret panels found the tilted region in non-IID, grouped/temporal
    and shift regimes, which is exactly what their stress module generates.
  - **Low for the tilt itself**, since O'Prior's curriculum is static.
- **What it changes for us.**
  - "Add a temporal/grouped generator" is no longer novel on its own.
  - The novel version is **adaptive**: let regret choose the *mixture weights over O'Prior-style
    families* online, compared against O'Prior's fixed schedule at matched compute.
  - Their statement that curriculum is schedule-dependent is a direct opening for an adaptive,
    principled schedule, which is what a KL-tilt over families would give.

### 5. Structural Coverage: Zhao, Thompson, Steinberg, Rahman, Bonilla, Ong — [arXiv:2609.06912](https://arxiv.org/abs/2609.06912)

- **What it does.**
  - Recovers the generators of TabICLv1, TabICLv2, TabSwift and Mitra.
  - Describes datasets with 21 structural descriptors that are independent of model performance.
  - Measures coverage and density of benchmark tasks under those priors.
  - Reports **TabICLv2 regression coverage of 0.579 on TabArena**. Stronger coverage generally goes
    with better relative performance, though "a nontrivial fraction" of datasets go the other way.
  - It is a diagnostic only and proposes no changes to the priors.
- **Overlap.** It partly overlaps with our regret panels, which are the other kind of diagnostic
  (performance-based rather than structural).
- **What it changes for us.** It is complementary. The two can be combined: a region is a coverage
  gap **and** a regret region means "fix the prior here"; a coverage gap with no regret means "doesn't matter".
  This gives Direction 2 a principled targeting rule, and we can reuse their descriptors off the shelf.

### 6. TabForestPFN: den Breejen, Bae, Cha, Yun — [arXiv:2405.13396](https://arxiv.org/abs/2405.13396)

- **What it does.** Adds a forest generator of "unrealistic but complex" datasets. This improves
  fine-tuning, and mixing it with the original prior keeps zero-shot performance. Classification only.
- **What it changes for us.** More evidence that *adding complex families* helps. It does not
  compare against reweighting.

### 7. TabDPT: Ma et al., NeurIPS 2025 — [arXiv:2410.18164](https://arxiv.org/abs/2410.18164)

- **What it does.** Pretrains on 123 real OpenML datasets. It scales with model size and data, and
  is strong on regression (CTR23) and classification (CC18).
- **What it changes for us.** Real data alone can train a competitive TFM. This raises the bar for
  any claim that *synthetic* prior reshaping beats simply adding real data.

### 8. Towards Evaluating Data Priors for TFMs — [arXiv:2606.29241](https://arxiv.org/abs/2606.29241)

- **What it does.** A unified interface for public priors; trains the same model on each and
  finds that "different priors favor different downstream behaviors". It does not adapt priors.
- **What it changes for us.** It is a possible evaluation harness and baseline set for prior
  comparisons.

### 9. Decoupled PFNs — [arXiv:2605.06413](https://arxiv.org/abs/2605.06413) (the source of our decoupled-icl branch)

- **What it does.**
  - Shows that the epistemic/aleatoric split "is not identifiable in general from the posterior
    predictive distribution alone".
  - Uses the generator's privileged labels, a noiseless target and the noise variance, to train
    separate latent-signal and aleatoric heads. The prediction is their convolution.
  - Gains are in HPO, BO and active learning, using epistemic-only acquisition.
  - It does not address task selection or curriculum.
- **Overlap.** The decoupled heads are theirs. Our additions are CRPS quantile heads and the
  signal-regret *tilt*, the latter flawed (spec §4.7).
- **Use.** Cite it for the non-identifiability result and the privileged-label idea, which we
  reuse to *denoise* competitor regret.

## Meta-learning / DRO / reweighting literature

| Paper | Finding | Implication for D1 |
|---|---|---|
| [Arnold, Dhillon, Ravichandran, Soatto — *Uniform Sampling over Episode Difficulty*, NeurIPS 2021](https://arxiv.org/abs/2108.01662) | Sampling uniformly **over difficulty** beats curriculum and easy- or hard-mining in few-shot learning. | Direct evidence against a *hardness* tilt. Uniform-over-difficulty is itself a reweighting (it down-weights the common easy episodes), so reweighting can help; the *target* is what matters. It is a cheap extra arm: tilt toward flattening the regret histogram rather than toward high regret. |
| [Kumar, Deleu, Bengio — *The Effect of Diversity in Meta-Learning*, AAAI 2023](https://arxiv.org/abs/2201.11775) | More task diversity often gives no significant gain and sometimes hurts. | A caution for Direction 2 as well: adding families is not free. Measure the effect; don't assume it. |
| [Collins et al. — TR-MAML, NeurIPS 2020](https://arxiv.org/abs/2002.04766) | Minimax over tasks gives the best worst case at a slight cost in average performance. | DRO buys **worst-case / tail** performance, not the average. |
| [Wang, Lv, Feng, Xie, Huang — DR-MAML (CVaR over tasks)](https://arxiv.org/abs/2310.00708) | Tail-risk (CVaR) task reweighting improves worst-case sharply with average equal or better *(reported: sinusoid avg MSE 0.89 vs 1.02; worst 2.91 vs 3.89)*. | **The most supportive precedent.** A KL tilt is a smooth CVaR. **We evaluate the wrong metric**: we should report tail CRPS over tasks and worst-regime CRPS, not only the mean. |
| [Wang et al. — *Robust Fast Adaptation from Adversarially Explicit Task Distribution Generation*, KDD 2025](https://arxiv.org/abs/2407.19523) | A Stackelberg-game adversarial generator of the *task distribution* for meta-learning, robust under task-subpopulation shift. | **The closest precedent to φ-reshaping** (a learned adversarial task distribution), in generic meta-learning rather than PFNs. Its objective and regularizer were not verified from the abstract; read the full paper and cite it. |
| [Byrd & Lipton — *What is the Effect of Importance Weighting in Deep Learning?*, ICML 2019](https://arxiv.org/abs/1812.03372) | Importance weights change the model early, but "its effect diminishes over successive epochs". L2 and batch norm restore some of it. | Explains the "tilt ≈ uniform" pattern even at ESS < 1, especially with repeated passes over the same batch (our round scheme). Resampling proportional to w (not weighting the loss) is the standard fix. |
| Sagawa et al. — Group-DRO, ICLR 2020 (well known; not re-fetched) | Worst-group gains need strong regularization, and average accuracy usually drops. | Same message as TR-MAML: reweighting trades average for tail. |
| [Rubachev, Kotelnikov, Kartashev, Babenko — *On Finetuning Tabular Foundation Models*](https://arxiv.org/abs/2506.08982) | For TabPFNv2, full fine-tuning is the most practical option (better than parameter-efficient methods such as LoRA). It is less stable under gradual temporal shift. | Supports abandoning "LoRA" in favour of a low-lr full fine-tune with an anchor. Temporal shift, which is where our tilted region lives, is also where fine-tuning is least stable. |

## Unsupervised Environment Design / automated curriculum (RL): the closest precedent for *regret-as-reward*

The earlier sweep missed this literature, and it narrows our novelty claim.

| Paper | Finding | Implication for D1 |
|---|---|---|
| [Dennis, Jaques, Vinitsky, Bayen, Russell, Critch, Levine — PAIRED, *Emergent Complexity and Zero-shot Transfer via Unsupervised Environment Design*, NeurIPS 2020](https://arxiv.org/abs/2012.02096) | The environment adversary maximizes **regret**, defined as antagonist return minus protagonist return. It uses regret precisely because pure minimax produces **unsolvable** environments, whereas regret yields solvable, progressively harder ones. | **The same idea as our regret-vs-reference reward** (our GBDT/TabPFN reference plays the antagonist) and the same anti-collapse argument. "Regret as the adversary's reward" is **not novel in general**. RTFM (§0) has since applied it to PFN priors with a fixed external reference. What remains is a KL trust region anchored to p₀ and the proper-scoring-rule decomposition. The paper must cite PAIRED and position against it. |
| [Jiang, Grefenstette, Rocktäschel — Prioritized Level Replay, ICML 2021](https://arxiv.org/abs/2010.03934) | Samples training levels by estimated learning potential rather than uniformly (follow-up work uses regret-style scores). | Precedent for **adaptive reweighting of procedurally generated tasks**, which is our setting with "levels" replaced by "synthetic datasets". Check the exact score used before citing it as regret-based. |
| [Graves, Bellemare, Menick, Munos, Kavukcuoglu — *Automated Curriculum Learning for Neural Networks*, 2017](https://arxiv.org/abs/1704.03003) | A nonstationary multi-armed bandit (Exp3-style) chooses among **task families** using learning-progress rewards, in some cases halving the time to reach good performance. | **Direct precedent for "adaptive mixture over families".** Our family-level tilt is a KL-regularized bandit over generator families with a regret reward instead of learning progress. Include a learning-progress bandit as a baseline arm. |

Updated novelty statement (revised 2026-09-29, after finding RTFM): the individual ingredients all
have precedents, and so does their combination for PFN priors. Regret as reward comes from PAIRED,
a bandit over families from Graves et al. and the KL tilt from DRO. RTFM already combines them to
reshape a TFM's SCM prior and post-train on synthetic data. What is left is **an extension and a
comparison**:
- regression with a proper scoring rule and an oracle reference;
- a tilt anchored to the original prior, against RTFM's unanchored one;
- tilting below the settings level (per dataset, per SCM instance);
- evidence on whether settings-level shaping can work for a v2-class regression model at all.

## Is our goal already achieved?

| TabZZ claim or goal | Covered by | Status |
|---|---|---|
| Adversarial synthetic prior improves a TFM | APT (v1-era, raw loss plus resets); RTFM (TabPFN v2, classification) | **Covered**, including for a v2-class model (RTFM). Not shown for regression. |
| Regret against a reference as the adversary's reward | PAIRED (RL environment design); RTFM (PFN priors, best-of-baselines reference) | **Covered**, including for PFN priors. An *oracle* reference is not covered. |
| KL/ESS trust region, exponential tilt as KL-DRO | Hu & Hong (math), DR-MAML (CVaR analogue in meta-learning); RTFM (entropy-constrained softmax over settings) | **Covered** in its unanchored form (KL to uniform over search trials). A tilt anchored to the original prior p₀ is **open**. |
| Post-training a released TFM on real data | Real-TabPFN, Real-TabPFN-2.5 | **Covered** for TabPFN, uniformly weighted, classification (plus a 2.5 regression checkpoint). |
| *Targeted* (tilted) post-training | RTFM (synthetic data, classification) | **Covered** for classification on synthetic data. Open for regression. Real-data tilting failed for us. |
| Adding priors for regimes where the model is weak | Mitra (trees), O'Prior (shift/temporal/confounding), TabForestPFN | **Largely covered** as static design. |
| *Adaptive*, regret-driven mixture over prior families | Graves et al. 2017 (bandit over families, learning-progress reward, not TFMs); RTFM (adaptive softmax over TPE-found settings, TabPFN v2); O'Prior static schedule; Mitra static weights | **Covered for TFMs by RTFM** at the settings level. Adaptive weights over whole *generator families* (tree, temporal, shift) are a small step beyond it. |
| Regret as a diagnostic of prior weakness | Structural Coverage (a structural, not performance-based, diagnostic) | Partly covered; ours is complementary. |
| CRPS plus a monotone quantile head (D2) | Non-crossing quantile networks (cited in the paper) | Only the application is novel. |

## Recommended repositioning for the paper

> **Revised 2026-09-29.** RTFM already covers item 1 at the settings level. The recommended
> headline is now **anchored vs unanchored regret tilting of the prior, for regression**, with an
> RTFM arm on TabICL v2 regression as a required baseline, plus the settings / instance / draw
> variance split as the diagnostic of when settings-level shaping can work. Items 2 to 4 still
> apply; add the RTFM arm to every comparison.

1. **Headline:** "An adaptive, regret-driven mixture over prior families." The tilt acts over
   *families* (for example O'Prior/Mitra-style SCM, tree, temporal and shift generators), not over
   individual datasets or continuous HPs. Compare against (a) a uniform mixture, (b) Mitra-style
   fixed weights and (c) an O'Prior-style fixed curriculum, all at matched compute.
   - This dodges the dataset-level problems: the outcome-dependent weights, ESS≈1, and weights fading.
   - It also directly answers O'Prior's statement that curriculum is schedule-dependent.
2. **Post-training variant:** a Real-TabPFN recipe on TabICL v2 regression (low lr, L2-SP anchor,
   a fresh dataset each step), then the cross-fitted regret tilt vs uniform, reporting **tail and
   worst-regime CRPS** as well as the mean (following DR-MAML and TR-MAML).
3. **Against APT:** keep the incentive argument, but earn it empirically. Fix the degenerate-data
   reward (the floor bug), then show that regret-driven φ does *not* drift to degenerate data where
   raw-loss ascent does. Test APT's "diversity, not hardness" explanation directly, with a
   permuted-weights arm that keeps the ESS but targets randomly.
4. **Citation fixes:**
   - tex:108 wrongly cites `mitra2025` for real-data continued pretraining.
   - Add RTFM (arXiv:2512.03307), O'Prior, Structural Coverage, TabDPT, Real-TabPFN-2.5, Arnold et al., DR-MAML, TR-MAML,
     Wang et al. KDD 2025, and Byrd & Lipton.
