# Code audit — Section 5 "Reshaping the Generator" vs. `adversarial-post-training.tex`

**Date:** 2026-07-15
**Scope:** Does the D1 prior-reshaping code implement the Section 5 equations
(`shapingobj`, `scorelatent`, `reinforce`, `enum`, `reparam`) correctly?
**Verdict:** The estimators (reward, score-function, pathwise) are faithful. The
**trust-region penalty deviates from `shapingobj`** in coefficient and scale, and two
lesser items (`enum` unimplemented; a reparam bias) remain. None is on the headline
post-training path — reshaping is the optional Section 5 ablation — but they matter for
any run that turns the φ-player on.

Files audited: `priors/shaping.py`, `priors/learnable_hp_prior.py`, `priors/hp_guards.py`,
`priors/differentiable_scm.py`, `training/scheme/alternating.py`, `tests/test_shaping.py`.

---

## 1. Equation → code map

| Tex object | Meaning | Code | Status |
|---|---|---|---|
| `shapingobj` | $\max_\phi \mathbb E_{p_\phi}[g_\theta]-\tfrac1\beta\mathrm{KL}(p_\phi\|p_{\phi_0})$ | `alternating.py` assembles `phi_loss` | **Partial** — penalty coefficient wrong (§3.1, §3.2) |
| `scorelatent` | $\nabla_\phi J=\mathbb E[g\,\nabla_\phi\log p_\phi(\psi)]$ on the joint/latent path | `LearnableHPPrior._sample_hp_values` builds `log_prob=Σ_j log p_φ(c_j)` | **Correct** |
| `reinforce` | $\tfrac1N\sum_i (g_i-\bar g)\nabla_\phi\log p_\phi(\psi_i)$ | `shaping.reinforce_grad` | **Correct estimator; missing $1/N$** (§3.2) |
| `enum` | exact categorical marginalization (Rao–Blackwell) | — | **Not implemented** (optional, §4.1) |
| `reparam` | pathwise gradient for continuous knobs | `differentiable_scm.py` + reparam branch in `alternating.py` | **Correct but biased** (§4.2) |

---

## 2. What is correct

**Latent-path score (`scorelatent`).** `_sample_hp_values` accumulates one log-prob term
per HP draw, `log p_φ(ψ)=Σ_j log p_φ(c_j | c_{<j})`, with values drawn via `.sample()`
(no path gradient) so the gradient flows only through φ. This is the score of the joint /
execution trace, correctly avoiding the intractable marginal $p_\phi(D)$. The categorical
term `log_softmax(logits)[idx]` has gradient $e_c-\pi$, exactly the tex expression.

**Score-function + baseline (`reinforce`).** `reinforce_grad` uses advantage
$(g_i-\bar g)$ with the batch mean as control variate, `g` detached. Sign and
variance-reduction are both covered by `tests/test_shaping.py`
(`test_reinforce_grad_matches_policy_gradient_direction`,
`test_variance_reduction_lowers_gradient_variance`).

**Ascent direction.** `alternating.py` sets `phi_loss = -pseudo_loss.sum()`, so gradient
*descent* by `phi_optimizer` ascends $\mathbb E_{p_\phi}[g_\theta]$ — moves the prior toward
harder datasets, as intended. The reparam pathwise term uses the same `-mean` convention.

**Pathwise wiring (`reparam`).** `generate_reparam_dataset` → `DifferentiableMLPSCM`
reconstructs $W=\texttt{init\_std}\cdot\text{mask}\cdot\varepsilon$ plus differentiable
noise; `_REPARAM_HPS = (init_std, noise_std)` are drawn with `rsample` and **excluded from
`log_prob`**, so there is no double-counting between the pathwise and score terms. This
realizes "the two coexist: reparameterization for the continuous knobs, the score function
for the discrete structure." (Note: the TODO at `learnable_hp_prior.py:112` claiming Phase B
is "not wired" is **stale** — `sample()` does branch to `generate_reparam_dataset`.)

**KL formulas.** `hp_guards.kl_from_init` implements KL for Normal (log-space), Beta, and
Categorical meta-distributions; all three are mathematically correct.

---

## 3. Discrepancies vs. `shapingobj`

### 3.1 The KL coefficient is not $1/\beta$ (primary gap)

`shapingobj` specifies the penalty coefficient as $1/\beta$ — the **same** $\beta$ as the
tilt/softmax temperature; this is the whole "ownership" point of Section 5 (the trust
region survives as a penalty *at the same temperature*). The code instead uses an
independent, fixed `guard_cfg.kl_weight = 0.1` (`config/base.py`), never bound to
`1/effective_beta`. With `beta_mode="ess"` re-solving β every step (`alternating.py`
`solve_beta_for_ess`) while `kl_weight` stays fixed, the implemented trust region does not
track the temperature the equation ties it to.

### 3.2 The score term is summed without $1/N$ → trust region ~$N\times$ too weak

`reinforce_grad`'s docstring says $\tfrac1N\sum$, but the consumer does
`-pseudo_loss.sum()` (no $1/N$), whereas the KL and entropy guards are $O(1)$. Relative to
the normalized `shapingobj` gradient, the effective penalty coefficient is `kl_weight/N`
— e.g. $0.1/64\approx1.6\text{e-}3$ against a nominal $1/\beta=1$. Combined with §3.1, the
$-\tfrac1\beta\mathrm{KL}$ term is far weaker than written; in practice φ is held back
mostly by the hard `clamp_phi` rails, not by the trust region.

### 3.3 The penalty is the latent-path KL, not the dataset KL

`kl_from_init` sums KLs of the HP meta-distributions, i.e.
$\mathrm{KL}(p_\phi(\psi)\|p_{\phi_0}(\psi))$, which upper-bounds
$\mathrm{KL}(p_\phi(D)\|p_{\phi_0}(D))$ by the data-processing inequality (the channel
$p(D\mid\psi)$ is φ-independent). This is a **consistent, conservative surrogate** — same
latent-path philosophy as the score estimator — not a bug. But `shapingobj` is written over
$p_\phi(D)$, so the substitution should be stated (in tex or code).

---

## 4. Not implemented / caveats

### 4.1 `enum` (exact categorical marginalization) — absent, acceptable

Discrete choices always use the score function; the exact-marginalization / Rao–Blackwell
variant of `enum` is not implemented. The tex presents it as an *optional* variance-reducer
("the score function is not actually necessary… the obstruction is cost"), so this is a
legitimate omission, not an error. Worth a one-line note in the paper that the released code
uses the score-function path throughout.

### 4.2 Reparam bias from silent detachment

In `differentiable_scm.py:157`, NaN/exploded SCM draws are replaced with
`torch.zeros_like(X)`, which detaches them from the graph; those samples (in-code estimate:
~1/4 at the current `init_std` range) contribute **zero** φ-gradient silently, biasing the
pathwise estimator toward the well-behaved region. Already flagged as a TODO in-code.

---

## 5. Remediation plan

Ordered by fidelity impact. Items 1–2 are the ones that make the code match `shapingobj`.

1. **Bind the trust-region coefficient to the temperature.** Replace the fixed
   `kl_weight` with `1/effective_beta` (or a documented constant multiple thereof) so the
   penalty tracks β when `beta_mode="ess"`. Touch: `alternating.py` (pass `effective_beta`
   into the guard term), `config/base.py` (deprecate/rename `kl_weight` to a scale on
   $1/\beta$). Add a test asserting the KL-term gradient scales as $1/\beta$.

2. **Normalize the score term by $N$.** Either divide `pseudo_loss.sum()` by
   `batch_size`, or return a mean from `reinforce_grad`, so the data term and the $O(1)$
   guards live at the same scale (and match the `reinforce` equation). Update the
   `test_shaping.py` expectations (currently they assert the summed convention). Do this
   **with** item 1 — changing one without the other just relocates the mismatch.

3. **State the latent-path KL substitution.** One sentence in Section 5 (or a code
   docstring) noting the penalty uses $\mathrm{KL}(p_\phi(\psi)\|p_{\phi_0}(\psi))$, an
   upper bound on the dataset KL. No code change.

4. **De-bias the reparam path (only if Phase B graduates from ablation).** Narrow the
   `init_std` upper bound, or reject exploded draws grad-preservingly (resample rather than
   zero), so detached samples do not silently zero the gradient. Touch:
   `differentiable_scm.py`. Track the detached fraction as a logged metric first.

5. **Remove the stale TODO** at `learnable_hp_prior.py:112` (Phase B is wired).

6. **(Optional) Implement `enum` for the low-cardinality global knobs** (graph depth,
   function-class selection) as the tex's hybrid, or add a paper footnote that the code
   ships the score-function path only.

### Scoping note

Per `CLAUDE.md` and the experiments plan, D1 reshaping is the **optional Section 5
ablation**, not the headline post-training procedure (which freezes φ = φ₀ and uses SNIS
reweighting alone). So items 1–2 are prerequisites for the *reshaping ablation* to be a
faithful test of `shapingobj`, but do not block the headline runs. If the ablation is
descoped, prefer amending the tex (state the independent guard coefficient) over changing
the code.
