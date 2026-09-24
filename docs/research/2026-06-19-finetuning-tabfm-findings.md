# Distilled findings — "On Finetuning Tabular Foundation Models" (arXiv 2506.08982, 2025)

Source studies **TabPFNv2**, not TabICL v2, but the two are sibling in-context tabular
foundation models with the same inter-sample-attention prediction mechanism, so the
mechanistic results transfer. This note keeps only what bears on TabZZ.

---

## 1. The core mechanistic claim: ICL tabular FMs are implicit retrievers

The paper's central evidence-backed claim is that TabPFNv2 predicts like a retrieval /
weighted-kNN model (ModernNCA, TabR), **not** via implicit SGD or algorithmic circuits.

- In the last layer, query (test token) × key (in-context sample) dot products act as a
  learned similarity; attention softmax weights training targets by it.
- Evidence: in-context TabPFNv2's per-dataset improvement over MLP correlates **0.89**
  (Pearson) with ModernNCA, only **0.53** with the equally-strong MLP-PLR. Retrieval, not
  raw capacity, is the shared factor.
- A weighted average of training targets using only the final-layer attention scores
  already approximates the test target well — and does so *markedly better* after
  finetuning.

**Why this matters for TabZZ.** This is direct external support for the project's
`ScoringRule` / retrieval framing and for treating the head as approximating a predictive
*distribution* over neighbours. For D2 it suggests the regression target the model is
really fitting is a target-similarity-weighted neighbourhood — a CRPS / proper-scoring-rule
loss is the natural objective for sharpening that predictive distribution, and is
better-motivated than heuristic ordinal CE (consistent with the design note's
"CRPS qualifies; ordinal CE does not" stance).

## 2. What finetuning actually changes

Finetuning **refines the query-key similarity** so dot products track true target
similarity more closely. Consequence: attention entropy *drops* (mass concentrates on
fewer, more relevant neighbours), and **the bulk of the performance gain comes from exactly
the samples whose attention sharpened** (most negative ΔError ↔ most negative Δentropy).

**For TabZZ.** Gives a concrete, cheap diagnostic to instrument D1/D2 runs:
track last-layer attention entropy and the ΔError-vs-Δentropy relationship before/after a
change. If a prior-refinement (D1) or loss (D2) change helps, expect it to show up as
sharper, better-aligned retrieval — not just an aggregate metric move. Useful for
attributing *why* a change worked.

## 3. Full finetuning beats PEFT — and pretrain-from-scratch

- Properly configured **full finetuning ≥ LoRA / last-layers / LN+head+embed**, and is
  also the *fastest to converge* (Table: Full is cheapest wall-clock). Earlier claims that
  partial tuning is needed to avoid overfitting were a TabPFN**v1** artifact; v2 did not
  overfit. So PEFT inductive bias buys little here.
- Pretraining on the synthetic prior beats training-from-scratch, and the gap is dataset
  dependent (e.g. California: prior gives a boost from-scratch never reaches; Adult/Churn:
  from-scratch catches up at large n). **Finetuning helps more on larger target datasets;**
  on small ones gains are often statistically insignificant vs pure ICL.

**For TabZZ.** (a) If/when TabZZ evaluates adapted models, full finetuning is the right
default baseline — don't burn cycles defending LoRA. (b) The from-scratch vs prior gap is
exactly the lever D1 targets: the value of the synthetic prior is real but uneven across
datasets, which is the case for *improving the prior* (adversarial refinement) rather than
just adapting downstream.

## 4. Numerical feature embeddings (PLR / piecewise-linear) added ~nothing

Bolting untied linear or PLR embeddings onto TabPFNv2 before finetuning had marginal
effect — the backbone seems to have already learned the feature transforms, *or* a better
embedding scheme would have to be introduced **during pretraining**.

**For TabZZ.** Don't expect free wins from feature-embedding tricks at adapt time. If
embedding improvements are wanted, the paper points to pretraining-time changes — which is
TabZZ's domain (prior + loss at pretraining), so this is an opening rather than a dead end.

## 5. Training-batch / prediction-length ablation

Holding context size fixed and increasing the *prediction* sequence length (objects scored
per gradient step) monotonically improved results: pred-length 2 → 128 → **1024** best on
nearly every dataset. They use 1024 scored objects per step.

**For TabZZ.** Confirms the existing choice of ~1024 loss objects per gradient step is
well-founded, and that the per-dataset unreduced `(B,)` loss should be computed over a large
prediction block, not a handful of rows. Worth keeping prediction length high when tuning D2
losses so gradient estimates stay low-variance.

## 6. Robustness gap under temporal shift (TabReD)

On TabReD (temporal shift, rich engineered features) TabPFNv2 and its finetunes are
**less stable** than parametric SoTA (TabM); finetuning even *degrades* on Sberbank Housing.
The authors attribute this to retrieval-based prediction breaking under distribution shift.

**For TabZZ.** Most strategically relevant point for D1. If the mechanism is retrieval and
retrieval fails under shift, then adversarial prior refinement that exposes the model to
harder / shifted synthetic priors is attacking a documented, real failure mode — and shift
robustness is a strong evaluation axis to claim. Be aware regression under shift is where
the SOTA-on-academic story falls apart, so TabZZ regression results should be reported on
shifted/TabReD-like data, not only clean academic benchmarks.

---

## One-line takeaways

- Retrieval mechanism (0.89 corr w/ ModernNCA) → motivates proper-scoring-rule / CRPS loss
  for D2 and the shared `ScoringRule` protocol.
- Finetuning = sharper, better-aligned attention; entropy drop is a usable diagnostic.
- Full finetuning is the strong, fast baseline; PEFT is unnecessary at 7M scale.
- Feature-embedding gains live at *pretraining* time (TabZZ's lane), not adapt time.
- Keep prediction length ~1024 for low-variance D2 loss gradients.
- Retrieval breaks under temporal shift → the headline opportunity for D1; evaluate on
  shifted data.

> Caveat: all results are on TabPFNv2 with datasets ≤ ~1M cells (single-80GB-GPU finetuning
> limit). Mechanistic transfer to TabICL v2 is plausible (same attention-retrieval design)
> but not directly demonstrated.

---

## 7. Finetuning variants beyond LoRA — what actually fits

The paper only pitted full FT against LoRA, last-layers, LN+head+embed, and feature
embeddings. That's a narrow slice of the PEFT space. The right way to choose for TabZZ is
not "which PEFT is trendy" but "which one targets the documented mechanism (sharpen
last-layer query–key similarity in the dataset-wise ICL stage) and composes with D1/D2."

### TabICL's structure dictates *where*, not just *how*, to adapt

TabICL is three stages with different jobs (dims ~128, 8 heads):

1. **Column-wise** Set Transformer (ISAB, 128 inducing vectors) — feature embedding.
2. **Row-wise** transformer — 4 trainable [CLS] tokens + RoPE aggregate a row into a vector.
3. **Dataset-wise ICL** transformer — inter-sample attention; **this is the retriever.**

The paper's two relevant findings localize the adaptation budget:
- finetuning works by improving query–key alignment in the **last ICL layer** (stage 3), and
- feature-embedding changes were **marginal** (stage 1 already trained).

So spend adaptation capacity on **stage 3 (and the head)**, not stage 1. Most generic PEFT
papers assume a uniform LLM stack; here the architecture says otherwise.

### Ranked shortlist

**Tier A — directly target the retrieval mechanism / architecture-native**

- **Surgical Q/K(/V) finetuning of the dataset-wise ICL attention** (selective FT, HiFi-style).
  The mechanism *is* the Q·K dot product in stage 3; tune exactly those projection matrices
  (optionally last layer only) and the head, freeze everything else. Smallest change that can
  actually rotate the Q/K subspace (which (IA)³/VeRA cannot). First thing to try.
- **Context / prompt tuning (TuneTables-style):** learn a compact set of synthetic
  context rows+labels instead of touching weights. This is the most ICL-native option:
  you are directly learning *what gets retrieved*. Pays off three ways for TabZZ — (a)
  attacks the paper's scalability limit (distill a big/streamed dataset into a fixed learned
  context), (b) is fully orthogonal to weights so it composes with D1/D2, (c) a learned
  context is conceptually a *learned downstream prior*, which dovetails with D1's prior
  framing. Strong candidate, arguably the most interesting research direction here.
- **[CLS]-token tuning (stage 2):** the 4 row-wise [CLS] tokens are a built-in soft-prompt
  surface — tune just their embeddings (a few hundred params). Cheap, architecture-native,
  under-explored; good ablation rung between "nothing" and full FT.

**Tier B — better low-rank, where a low-rank adapter is still wanted**

- **DoRA** (magnitude–direction decomposition): tracks full-FT learning dynamics better than
  LoRA, so it's the most likely PEFT to *close the gap to full FT* the paper measured.
  The natural drop-in replacement for the paper's LoRA arm. Apply to stage-3 attention.
- **AdaLoRA** (SVD-based adaptive rank): lets the budget concentrate on the layers that
  matter (stage 3) instead of uniform rank — good fit given the localized mechanism.

**Tier C — cheap selective baselines (small-model regime favours these)**

- **BitFit** (bias-only) and **LayerNorm-only** tuning: literature shows these are
  competitive specifically on small models, and TabICL is small. Worth keeping as the
  floor of the PEFT comparison (the paper bundled LN with head+embed; isolate it).

**Tier D — likely too weak / poor fit (predict, then confirm)**

- **(IA)³ / VeRA:** only rescale or share frozen random bases; they multiplicatively gate
  attention but **cannot rotate the Q/K geometry**, which is precisely the change the paper
  attributes finetuning's gains to. Expect underperformance on this mechanism — useful as a
  negative control more than a contender.
- **Heavy stage-1 / feature-embedding adapters:** paper already showed marginal effect.

### Cross-cutting notes for TabZZ

- **Regression compatibility:** every Tier A/B option composes cleanly with a custom D2 loss
  that returns unreduced `(B,)` — prompt tuning and selective Q/K tuning especially, since
  they don't touch the loss/reduction path.
- **The bar is full FT, and full FT was *fastest*.** At this model scale PEFT can't justify
  itself on memory. A PEFT variant earns its place here only by buying something full FT
  can't: **scalability** (context tuning), **shift robustness** (regularization under the
  TabReD failure mode), or **composability** with D1/D2. Evaluate against those, not param
  count.
- **Diagnostic carries over:** judge any variant by whether it reproduces the entropy-drop /
  better Q·K-vs-target-similarity signature, not just the aggregate metric.
