# Tabular Foundation Models: TabPFN & TabICL

* **TabPFN:** https://github.com/PriorLabs/tabpfn *(Prior Labs)*
* **TabICL:** https://github.com/soda-inria/tabicl *(Soda-Inria)*

---

## Quick Comparison

| | TabPFN | TabICL |
|---|---|---|
| **Current version** | v3 (default) | v2 (default) |
| **Tasks** | Classification, Regression | Classification, Regression |
| **Max training samples** | ~10K (GPU) | 100K+ (GPU), 500K with offloading |
| **Max features** | ~500 | 2,000 |
| **KV cache** | Yes | Yes |
| **License** | Non-commercial (v3 weights) | Apache 2.0 |
| **Speed (H100, 50K×100)** | ~100s | ~10s |

---

## Usage

Both models expose a scikit-learn-compatible API:

```python
# TabPFN
from tabpfn import TabPFNClassifier, TabPFNRegressor

clf = TabPFNClassifier()          # downloads TabPFN-3 checkpoint on first use
clf.fit(X_train, y_train)         # caches training data, no gradient update
preds = clf.predict(X_test)       # forward pass with full context

# TabICL
from tabicl import TabICLClassifier, TabICLRegressor

clf = TabICLClassifier(kv_cache=True)   # enable KV cache for fast repeated inference
clf.fit(X_train, y_train)               # builds KV projections for train data
preds = clf.predict(X_test)             # only processes test data
```

### Switching model versions

```python
# TabPFN: select version explicitly
from tabpfn.constants import ModelVersion
clf = TabPFNClassifier.create_default_for_version(ModelVersion.V2_6)

# TabICL: select checkpoint explicitly
clf = TabICLClassifier(checkpoint_version="tabicl-classifier-v1-20250208.ckpt")
```

### Key TabICL parameters

```python
TabICLClassifier(
    n_estimators=8,               # ensemble size — more = better but slower
    feat_shuffle_method="latin",  # feature permutation strategy
    kv_cache=False,               # cache train KV projections for reuse
    device=None,                  # auto-selects CUDA/CPU; use "mps" for Apple Silicon
    use_amp="auto",               # automatic mixed precision
    offload_mode="auto",          # CPU/disk offloading for large datasets
)
```

---

## 1. TabPFN Architecture

### Directory Tree (`src/tabpfn/`)

```text
src/tabpfn/
├── classifier.py                   # TabPFNClassifier (sklearn entry point)
├── regressor.py                    # TabPFNRegressor (sklearn entry point)
├── inference.py                    # Core forward pass orchestration
├── inference_config.py             # Runtime inference settings
├── constants.py                    # ModelVersion enum (V2_5, V2_6, V3)
├── checkpoint.py                   # Checkpoint download and loading
├── model_loading.py                # save_fitted_tabpfn_model / load_fitted_tabpfn_model
├── architectures/
│   ├── tabpfn_v2_5.py              # v2.5 architecture
│   ├── tabpfn_v2_6.py              # v2.6 architecture
│   ├── tabpfn_v3.py                # v3 architecture (current default)
│   ├── interface.py                # Architecture / ArchitectureConfig base classes
│   ├── kv_cache.py                 # KVCache, KVCacheEntry, QuantizedKVCacheEntry
│   ├── base/
│   │   ├── transformer.py          # Core transformer block
│   │   ├── attention/              # Full attention implementation
│   │   ├── thinking_tokens.py      # Thinking tokens (v3 only)
│   │   ├── bar_distribution.py     # Bucket regression output distribution
│   │   └── memory.py               # Memory-efficient attention utils
│   ├── encoders/
│   │   ├── pipeline_interfaces.py  # Encoder pipeline entry point
│   │   └── steps/                  # Per-column encoding steps (NaN, frequency, etc.)
│   └── shared/
│       ├── column_embeddings.py    # Learned column identity embeddings
│       ├── chunked_evaluate.py     # Chunked row/col evaluation for large inputs
│       └── scaled_dot_product_attention.py
└── preprocessing/
    ├── ensemble.py                 # Multi-config preprocessing ensemble
    ├── steps/                      # Quantile transform, categorical encoding, SVD, etc.
    └── torch/                      # GPU-accelerated preprocessing ops
```

### Forward Pass Data Flow (v3)

```
fit(X_train, y_train)
    └── preprocessing ensemble → multiple transformed views of training data
        └── cached as context tensors (no gradient)

predict(X_test)
    └── preprocessing (same configs as fit)
        └── [B, R, C] tensor  (R = train_rows + test_rows, C = features)
            │
            ▼
    Distribution Embedder (per column, induced self-attention / ISAB)
    → column-aware feature embeddings  [B, R, E]
            │
            ▼
    Interleaved Row-attention + Column-attention blocks
    → contextualised row representations
            │
            ▼
    Thinking Tokens (v3) → additional reasoning capacity
            │
            ▼
    Output head → class logits / BARDistribution quantiles
```

### Core Classes

#### `classifier.py` / `regressor.py`
* `TabPFNClassifier(BaseEstimator, ClassifierMixin)`
* `fit(X, y)` — zero-gradient; validates, preprocesses, caches `(X_train, y_train)` as the in-context support set.
* `predict_proba(X_test)` — concatenates cached train data with `X_test` along the row dimension; runs a single forward pass.
* `create_default_for_version(ModelVersion)` — classmethod to select v2.5, v2.6, or v3.

#### `architectures/tabpfn_v3.py` — `TabPFNV3Config`
Pydantic dataclass controlling the v3 architecture. Key fields:
* `embed_dim: int = 128` — base embedding dimension throughout the model.
* `dist_embed_num_blocks: int = 3` — number of ISAB blocks in the distribution embedder.
* Shape convention: `B=batch, R=rows, C=columns, E=embed_dim, N=train_rows, M=test_rows`.

#### `architectures/kv_cache.py` — `KVCache`
Pre-computes and stores key/value projections for the training context. Supports quantized entries (`QuantizedKVCacheEntry`) to reduce VRAM.

#### `architectures/base/thinking_tokens.py`
Extra learnable tokens prepended to the sequence in v3, giving the model additional capacity before producing output logits.

#### `preprocessing/ensemble.py`
Runs the same input through multiple preprocessing configurations (different quantile transforms, feature shuffles) and averages predictions — the primary source of TabPFN's robustness without hyperparameter tuning.

---

## 2. TabICL Architecture

### Directory Tree (`src/tabicl/`)

```text
src/tabicl/
├── __init__.py                     # TabICLClassifier, TabICLRegressor, InferenceConfig
├── _sklearn/
│   ├── classifier.py               # TabICLClassifier (sklearn entry point)
│   ├── regressor.py                # TabICLRegressor (sklearn entry point)
│   ├── base.py                     # Shared fit/predict logic
│   └── preprocessing.py            # Outlier clipping, normalization, label encoding
└── _model/
    ├── tabicl.py                   # TabICL(nn.Module) — top-level PyTorch module
    ├── embedding.py                # ColEmbedding — stage 1
    ├── interaction.py              # RowInteraction — stage 2
    ├── learning.py                 # ICLearning — stage 3
    ├── encoders.py                 # TFcol, TFrow sub-modules
    ├── attention.py                # Attention implementations
    ├── rope.py                     # Rotary position embeddings (RoPE)
    ├── ssmax.py                    # Scalable softmax (SSMax)
    ├── kv_cache.py                 # TabICLCache
    ├── quantile_dist.py            # QuantileToDistribution (regression output)
    ├── layers.py                   # Shared layer primitives
    └── inference_config.py         # InferenceConfig
```

### Forward Pass Data Flow

```
fit(X_train, y_train)
    └── preprocessing (outlier clip, normalize, label encode)
        └── [if kv_cache=True] build TabICLCache from train data
            └── cached K/V projections stored in memory

predict(X_test)
    └── preprocessing
        └── feature shuffle ensemble (latin_square / n_estimators permutations)
            │
            ▼
    Stage 1 — ColEmbedding (TFcol, per-column ISAB)
    Each column's value distribution is embedded independently via
    induced self-attention, producing distribution-aware feature maps.
            │
            ▼
    Stage 2 — RowInteraction (TFrow)
    Cross-feature self-attention compresses each row's feature vector
    into a fixed-size set of CLS tokens, neutralizing high dimensionality.
            │
            ▼
    Stage 3 — ICLearning (TFicl)
    Seq2seq transformer over [train_tokens | test_tokens].
    Test tokens attend to train tokens via causal masking.
    Produces per-test-row logits (classification) or quantiles (regression).
            │
            ▼
    Ensemble average across permutations → final prediction
```

### Core Classes

#### `_sklearn/base.py` — `TabICLBase`
Shared `fit` / `predict` logic. `fit` stores preprocessed training data and optionally builds the KV cache. `predict` runs the full ensemble pipeline and averages logits across permutations.

#### `_model/tabicl.py` — `TabICL(nn.Module)`
Top-level PyTorch module. Wires `ColEmbedding → RowInteraction → ICLearning`. Takes raw tensors; all sklearn-level preprocessing happens upstream.
* `max_classes=0` → regression mode (quantile output via `QuantileToDistribution`).
* `max_classes>0` → classification mode; mixed-radix ensembling handles `n_classes > max_classes`.

#### `_model/embedding.py` — `ColEmbedding`
Wraps `TFcol` (induced set attention blocks). Operates column-by-column so column count doesn't affect sequence length in this stage. `col_ssmax` controls SSMax usage for scalability.

#### `_model/interaction.py` — `RowInteraction`
Wraps `TFrow`. Self-attention across all features of a row, then pools to a fixed number of CLS tokens — this is what allows TabICL to handle 2,000-feature datasets without quadratic cost in the ICL stage.

#### `_model/learning.py` — `ICLearning`
The in-context learning transformer. Receives CLS-compressed row tokens from both train and test sets; test tokens attend into train tokens to produce final predictions.

#### `_model/kv_cache.py` — `TabICLCache`
Stores projected K/V tensors for the training context. Built once during `fit(kv_cache=True)`, reused across `predict` calls. Trade-off: extra VRAM for significant speedup on repeated inference.

#### `_model/ssmax.py` — SSMax (Scalable Softmax)
Custom attention normalisation in `TFcol`. Prevents attention score collapse when sequence length (number of samples) varies widely — critical for TabICL's sample-count range (300 → 100K).

---

## 3. Architectural Comparison

| Concern | TabPFN (v3) | TabICL (v2) |
|---|---|---|
| **Column encoding** | Distribution embedder (ISAB per column) + learned column identity embeddings | `TFcol` ISAB — features optionally grouped before row stage |
| **Row encoding** | Interleaved row + column attention over all rows simultaneously | `TFrow` compresses each row to fixed CLS tokens first |
| **ICL attention** | Single unified attention stack over train+test rows | Dedicated `ICLearning` seq2seq block; explicit train/test separation |
| **Ensembling** | Multi-config preprocessing ensemble | Feature shuffle permutations (`n_estimators`, latin square) |
| **Regression output** | `BARDistribution` (bucket-based) | `QuantileToDistribution` (quantile-based) |
| **Scaling mechanism** | Chunked evaluation, quantized KV cache | SSMax + CLS compression, CPU/disk offloading |
| **Extra capacity (v3)** | Thinking tokens | — |
