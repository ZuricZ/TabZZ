# Regret-Based Data Reweighting for Post-Training Tabular Foundation Models

Tabular foundation models such as TabPFN and TabICL are trained once on a fixed synthetic prior and then released. This project asks whether post-training a released model, here TabICL-v2 for regression, becomes more effective when the training budget is concentrated on the datasets where the model has the highest regret against a reference predictor, instead of being spread uniformly. In a controlled evaluation with seeds paired across configurations, the answer is no: post-training helps a little, and reweighting adds nothing to that gain.

**Writeup:** [`paper/adversarial-post-training.pdf`](paper/adversarial-post-training.pdf) (12 pages plus references and appendix). The full design and results history is indexed in [`docs/README.md`](docs/README.md).

[<img src="paper/figs/thumbnail.png" width="220" align="right" alt="First page of the writeup" />](paper/adversarial-post-training.pdf)

## Approach

The training distribution is tilted towards high-regret datasets as the worst case of a KL-regularized (distributionally robust) objective, which has a closed-form exponential-tilt solution and an exact fixed-weight gradient. Regret is measured against one of two references: gradient-boosted trees fit on the same context, or a cause-conditional oracle that knows the data-generating process. The tilt is applied to individual datasets (weights self-normalized per batch, or a running normalizer with truncation and a Pareto tail diagnostic) and to cells of generator settings, as a reweighting in the style of RTFM. Two post-training regimes are tested: continued pre-training on the model's own synthetic prior, and real-data post-training on a leakage-audited corpus of 105 OpenML datasets with synthetic replay. Every reweighted run has a matched uniform control, five seeds, and is scored on 16 held-out BeyondArena regression tasks with task-level paired statistics.

## Key results

<p align="center"><img src="paper/figs/crps_differences.png" width="720" alt="Paired CRPS differences with 95% confidence intervals: every configuration against the released model (top) and every reweighted configuration against its matched uniform control (bottom)" /></p>

Difference in mean CRPS against the released model (negative is better), 16 tasks, five seeds unless noted:

| Configuration | Regime | vs released model | vs matched uniform control |
|---|---|---|---|
| Released TabICL-v2 | | 0.3521 (mean CRPS) | |
| Uniform | real-data post-training | −0.43% (p = 0.024) | |
| GBDT regret weights | real-data post-training | −0.18% (p = 0.034) | +0.26% (p = 0.019), worse |
| Uniform | continued pre-training | −0.47% (p = 0.040) | |
| Oracle dataset weights, running normalizer | continued pre-training | −0.46% (p = 0.026) | +0.01% (p = 0.79) |
| Oracle dataset weights, per batch (3 seeds) | continued pre-training | −0.45% (p = 0.024) | +0.00% (p = 0.94) |
| Uniform over cells | continued pre-training | −0.44% (p = 0.034) | |
| Oracle cell weights | continued pre-training | −0.45% (p = 0.024) | −0.01% (p = 0.82) |
| GBDT cell weights | continued pre-training | −0.45% (p = 0.042) | −0.01% (p = 0.76) |

Post-training gives the same small gain from real or synthetic data. In continued pre-training every reweighting lands within 10⁻⁴ CRPS of its control, and the confidence intervals rule out an effect larger than about a quarter of the uniform gain. On real data the regret-weighted model is slightly worse than uniform training.

## What we learned

The reweighting had no effect because neither reference gives a useful signal. The released model beats the tree reference on most batches (about 80% of logged steps have zero clamped regret on real data), so the GBDT regret is mostly zero, and the small remainder pushes the temperature to values where the weights follow noise. The oracle regret is positive on almost every dataset, but the oracle is unattainable: its advantage lies in nearly noiseless functions that no learner, TabICL included, can fit from the context, and these instances stay hard even with four times more rows. Difficulty is a property of individual generator instances (intra-class correlation 0.96), and the generator hyperparameters explain only about a fifth of it, so a reweighting over settings cannot reach it either. A useful signal would need a reference the model can actually attain, applied at the level of instances. One engineering lesson also came out of it: a running importance-weight normalizer must truncate before it updates, or a single batch can silently cut the learning rate by two orders of magnitude.

## Companion result: the martingale gap

A Bayesian predictive is a martingale under predictive resampling: appending a row drawn from the predictive itself leaves the predictive unchanged on average. Martingale-posterior methods built on PFNs assume this property. We measured it for the released TabICL-v2 on 14 BeyondArena regression tasks, with a conjugate Bayesian linear model as an exactly coherent control. The gap, measured as the total variation between the current predictive and the average of its resampled updates, exceeds the control on every task and context size, and it grows over successive resampling steps. It costs little for ordinary prediction: averaging over resampled contexts improves CRPS by about 1% at 64 rows and not at all from 256 rows upwards. With the default settings, most of the gap at 1,024 rows comes from mixed-precision rounding; with full precision the median gap is still 18 times that of the control after one step and 40 times after ten. Methods that chain the model's own predictions over many steps should therefore not assume coherence, and should disable mixed precision at large contexts. Details are in the short paper [`paper/martingale-gap/martingale-gap.pdf`](paper/martingale-gap/martingale-gap.pdf).

## Repository layout

| Path | Contents |
|---|---|
| `src/tabzz/` | Library: adapters around the vendored TabICL (`adapters/`), CRPS loss and monotone quantile head (`losses/`), priors, regret references and tilt estimators (`priors/`), training loop and post-training schemes (`training/`), evaluation and paired statistics (`eval/`) |
| `experiments/paper1/` | Experiment harness: named configs (`configs.py`), single runs (`run_experiment.py`), the train, evaluate and compare driver (`g2_sweep.py`), the oracle probes, and the experiment log (`RESULTS.md`) |
| `docs/` | Design specs, plans, reviews and result reports, indexed in `docs/README.md` |
| `paper/` | The writeup (`adversarial-post-training.tex` and `.pdf`), its figure script (`figs/make_figs.py`), a short companion paper on the martingale gap of TabICL-v2 (`martingale-gap/`), and archived earlier versions (`archive/`) |
| `tests/` | Unit tests, CPU only |
| `third_party/tabicl/` | Vendored TabICL (git subtree), never edited; only `src/tabzz/adapters/` imports from it |

## Reproducing

**Environment.**

```bash
conda create -n tabzz python=3.13
conda activate tabzz
pip install -e third_party/tabicl   # the vendored TabICL, imported by src/tabzz/adapters/
pip install -e ".[dev]"      # runtime plus test and lint tooling
pip install -e ".[regret]"   # CatBoost, the GBDT regret reference (falls back to sklearn HistGBR)
pip install -e ".[bench]"    # BeyondArena / OpenML loaders for real-data evaluation
```

PyTorch 2.2 or newer is required; for GPU runs install a CUDA build that matches your toolkit, for example `conda install -n tabzz -c conda-forge "pytorch=*=cuda128*"`.

**Tests.** The suite is CPU only (the heavy TabICL forward pass is mocked where needed):

```bash
conda run -n tabzz python -m pytest tests/ -q
conda run -n tabzz ruff check .
```

**Experiments.** Every configuration in the writeup is a named entry in `experiments/paper1/configs.py`, and each was run with `experiments/paper1/g2_sweep.py`, which trains every seed, evaluates the selected checkpoint on BeyondArena, scores the released model the same way, and writes paired task-level statistics. It skips finished artifacts and resumes from mid-run checkpoints, so it is safe to rerun after a preemption. The runs used a single 24 GB GPU.

```bash
# Real-data post-training: uniform control and GBDT-regret reweighting (LoRA r16, 50/50 replay)
python -m experiments.paper1.g2_sweep --config g2_corpus_replay_lora --lrs 1e-4 --gammas 0 --seeds 0,1,2,3,4 --root runs/wrapup/corpus_replay
python -m experiments.paper1.g2_sweep --config g3_corpus_tilt_lora   --lrs 1e-4 --gammas 0 --seeds 0,1,2,3,4 --root runs/wrapup/corpus_tilt

# Continued pre-training on the synthetic prior (full fine-tune, L2-SP 0.003)
python -m experiments.paper1.g2_sweep --config s_synth_uniform_full   --lrs 1e-6 --gammas 0.003 --seeds 0,1,2,3,4 --root runs/wrapup/synth_uniform
python -m experiments.paper1.g2_sweep --config s_synth_oracle_tilt_rn --lrs 1e-6 --gammas 0.003 --seeds 0,1,2,3,4 --root runs/wrapup/synth_oracle_tilt_rn
```

The remaining configurations are `s_synth_oracle_tilt_full` (oracle dataset weights normalized per batch, three seeds), `s_synth_cells_uniform` (uniform over cells, the control for the cell weights), `s_synth_rtfm_gbdt` and `s_synth_rtfm_oracle` (cell weights). Any two finished runs can be compared with `experiments/paper1/compare_arms.py`; pass `--exclude-tasks 31` to reproduce the 16-task numbers of the writeup. `python paper/figs/make_figs.py` regenerates the figures (the forest plot from hard-coded results, the other two from the run logs when they are present).

**Martingale gap.** `experiments/paper1/martingale_probe.py` runs the probe for TabICL-v2 and the Bayesian linear control. Work is split over shards that can run in parallel; `--report` aggregates them, and `--amp off` gives the full-precision measurement.

```bash
python -m experiments.paper1.martingale_probe --out runs/martingale --shard 0 --num-shards 4   # likewise shards 1 to 3
python -m experiments.paper1.martingale_probe --out runs/martingale --report
python -m experiments.paper1.martingale_probe --out runs/martingale_ampoff --ctx 1024 --amp off
```

Results reported in the writeup come from `docs/reports/2026-10-05-wrapup-results.md`; every number in the LaTeX source carries a comment naming its source.
