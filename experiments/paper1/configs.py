"""Paper 1 experiment configurations.

One config per review §7 grid cell (prior × reward × loss × update × anchor).
Each full config has a corresponding ``_tiny`` smoke variant for local testing.

Grid dimensions:
    prior:  "tabicl" | "learnable"
    reward: "progress" | "regret" | "oracle"
    loss:   "nll" | "crps"
    update: "saddle" | "round"
    anchor: 0.0 (none) | 0.1 (distillation weight γ)

The headline cell is: prior=tabicl, reward=regret, loss=crps, update=round,
anchor=0.0.
"""

from dataclasses import dataclass

from tabzz.config.base import (
    LearnableHPConfig,
    ModelConfig,
    PriorConfig,
    SchemeConfig,
    TrainingConfig,
)


@dataclass
class ExperimentConfig:
    """Full configuration for one paper1 experiment.

    Attributes:
        name: Unique identifier for this config (key in CONFIGS).
        prior: Prior type, "tabicl" (frozen TabICL) or "learnable"
            (LearnableHPPrior).
        reward: Reward signal, "progress" (ProgressBaseline), "regret"
            (RegretBaseline / GBDT reference), or "oracle" (OracleBaseline).
        loss: Loss name passed to ``make_loss``, "nll" or "crps".
        update: Preset label ("saddle" or "round") consumed by
            ``_make_headline`` to derive ``scheme_cfg``, not itself a scheme
            class; the unified ``TrainingScheme`` runs every preset.
        anchor: Distillation weight γ (0.0 = disabled).
        seeds: List of random seeds to run for this config.
        model_cfg: Model architecture hyperparameters.
        prior_cfg: Prior (dataset generator) hyperparameters.
        training_cfg: Training loop hyperparameters.
        scheme_cfg: Unified scheme settings (init/data/adversary + loop knobs).
        learnable_hp_cfg: Learnable HP prior hyperparameters (None if
            prior == "tabicl").
    """

    name: str
    prior: str
    reward: str
    loss: str
    update: str
    anchor: float
    seeds: list[int]
    model_cfg: ModelConfig
    prior_cfg: PriorConfig
    training_cfg: TrainingConfig
    scheme_cfg: SchemeConfig
    learnable_hp_cfg: LearnableHPConfig | None = None


def _full_model(lora_rank: int = 0, pretrained: bool = False) -> ModelConfig:
    """Return the default full-size model config (cloud H100 runs).

    Args:
        lora_rank: LoRA rank. 0 disables LoRA (pre-training); >0 enables it
            (post-training under the "round" preset).
        pretrained: Load the released tabicl-regressor-v2 weights (post-training
            the real model). When True the released architecture is used.

    Returns:
        ModelConfig with default (full) dimensions.
    """
    return ModelConfig(task="regression", lora_rank=lora_rank, pretrained=pretrained)


def _tiny_model(lora_rank: int = 0) -> ModelConfig:
    """Return the tiny model config for local 4 GB VRAM smoke tests.

    Args:
        lora_rank: LoRA rank. 0 disables LoRA (pre-training); >0 enables it.

    Returns:
        ModelConfig.tiny() with task set to regression.
    """
    cfg = ModelConfig.tiny()
    cfg.task = "regression"
    cfg.lora_rank = lora_rank
    return cfg


def _full_prior() -> PriorConfig:
    """Return the default full-size prior config.

    Returns:
        PriorConfig with default hyperparameters (regression task).
    """
    return PriorConfig(task="regression")


def _tiny_prior() -> PriorConfig:
    """Return a small prior config for smoke tests.

    Returns:
        PriorConfig with reduced batch and sequence sizes (regression task).
    """
    return PriorConfig(task="regression", batch_size=2, max_seq_len=32)


def _full_training(seed: int = 0) -> TrainingConfig:
    """Return the default full-scale training config.

    Args:
        seed: Random seed.

    Returns:
        TrainingConfig with full hyperparameters.
    """
    return TrainingConfig(seed=seed)


def _tiny_training(seed: int = 0) -> TrainingConfig:
    """Return a minimal training config for smoke tests.

    Args:
        seed: Random seed.

    Returns:
        TrainingConfig with max_steps=20 and batch_size=2.
    """
    return TrainingConfig(seed=seed, max_steps=20, batch_size=2, device="cpu")


# ---------------------------------------------------------------------------
# Named configs
# ---------------------------------------------------------------------------


def _make_headline(
    name: str,
    *,
    prior: str = "tabicl",
    reward: str = "regret",
    loss: str = "crps",
    update: str = "round",
    anchor: float = 0.0,
    seeds: list[int] | None = None,
    tiny: bool = False,
    phi_lr: float = 1e-3,
    lora_rank: int | None = None,
    trainable: str = "auto",
    lr: float | None = None,
    adversary: str | None = None,
    anchor_kind: str | None = None,
    max_steps: int | None = None,
    lr_schedule: str | None = None,
    warmup_steps: int | None = None,
    max_seq_len: int | None = None,
    batch_size: int | None = None,
    val_every: int = 0,
    val_seq_len: int | None = None,
    patience: int = 0,
    fast_draw: bool = False,
    synthetic_frac: float | None = None,
    ess_target_frac: float | None = None,
    oracle_samples: int = 0,
    beta_mode: str | None = None,
    running_window: int | None = None,
    weight_cap: float | None = None,
    calib_batches: int | None = None,
) -> ExperimentConfig:
    """Build one experiment config. ``update`` is a preset label (spec F0).

    Preset mapping: "round" -> released init (full size), adversary reweight
    (none for *_uniform / uniform_control), 1000 steps, 8 batches per refresh;
    "saddle" -> scratch init, adversary reshape_hp for the learnable prior
    (reweight otherwise), training_cfg.max_steps, refresh every batch. Tiny
    variants always start from scratch (the released model is full-size).

    Args:
        name: Config identifier.
        prior: "tabicl", "learnable" or "real".
        reward: Baseline name for make_baseline.
        loss: Loss name for make_loss.
        update: Preset label, "round" or "saddle".
        anchor: Anchor weight γ (distillation by default when > 0).
        seeds: Seeds; defaults to [0] (tiny) or [0, 1, 2].
        tiny: Tiny model/prior/training.
        phi_lr: φ learning rate (learnable prior).
        lora_rank: Override LoRA rank.
        trainable: ModelConfig.trainable ("auto", "lora", "full", "head").
        lr: Override θ learning rate.
        adversary: Override the preset adversary.
        anchor_kind: Override the anchor kind ("l2sp" or "distill").
        max_steps: Override the step budget.
        lr_schedule: Override training_cfg.lr_schedule ("constant" default).
        warmup_steps: Override training_cfg.warmup_steps.
        max_seq_len: Override rows per training dataset (full size only).
        batch_size: Override datasets per batch (full size only).
        val_every: Validation cadence on OpenML held-out tasks (0 = off).
        val_seq_len: Rows per validation dataset (None = training length).
        patience: Early-stopping patience in validation checks (0 = off).
        fast_draw: RealDataPrior row sampling without a full-table shuffle.
        synthetic_frac: prior="replay"/"corpus_replay" only, share of synthetic batches.
        ess_target_frac: Override the ESS/B target of the β solver (tilt strength).
        oracle_samples: Oracle re-draws per target on the synthetic prior (0 = off).
        beta_mode: Override scheme_cfg.beta_mode ("ess" | "fixed" | "running").
        running_window: beta_mode="running", EMA horizon (batches) of Ẑ.
        weight_cap: beta_mode="running", cap weights at this multiple of uniform.
        calib_batches: beta_mode="running", batches used to calibrate β (4 when tiny).

    Returns:
        ExperimentConfig.
    """
    if seeds is None:
        seeds = [0] if tiny else [0, 1, 2]
    base_name = name.removesuffix("_tiny")
    if lora_rank is None:
        if "lora_r4" in base_name:
            lora_rank = 4
        elif "lora_r64" in base_name:
            lora_rank = 64
        elif update == "round":
            lora_rank = 4 if tiny else 16
        else:
            lora_rank = 0

    init = "released" if (update == "round" and not tiny) else "scratch"
    model_cfg = (
        _tiny_model(lora_rank) if tiny else _full_model(lora_rank, pretrained=init == "released")
    )
    model_cfg.trainable = trainable
    prior_cfg = _tiny_prior() if tiny else _full_prior()
    training_cfg = _tiny_training(seeds[0]) if tiny else _full_training(seeds[0])

    uniform = "uniform_control" in base_name or base_name.endswith("_uniform")
    if adversary is None:
        if uniform:
            adversary = "none"
        elif update == "saddle" and prior == "learnable":
            adversary = "reshape_hp"
        else:
            adversary = "reweight"

    if update == "round":
        steps = (10 if tiny else 60) if "stage0_smoke" in base_name else (20 if tiny else 1000)
        refresh = 4 if tiny else 8
    else:
        steps = training_cfg.max_steps
        refresh = 1
    training_cfg.max_steps = max_steps if (max_steps is not None and not tiny) else steps
    if lr is not None:
        training_cfg.lr = lr
    if lr_schedule is not None:
        training_cfg.lr_schedule = lr_schedule
    if warmup_steps is not None:
        training_cfg.warmup_steps = warmup_steps
    if not tiny:
        if max_seq_len is not None:
            prior_cfg.max_seq_len = max_seq_len
        if batch_size is not None:
            prior_cfg.batch_size = batch_size
    training_cfg.val_every = val_every
    training_cfg.val_seq_len = val_seq_len
    training_cfg.patience = patience
    prior_cfg.fast_draw = fast_draw
    prior_cfg.oracle_samples = oracle_samples
    if synthetic_frac is not None:
        prior_cfg.synthetic_frac = synthetic_frac

    scheme_cfg = SchemeConfig(
        init=init,
        data="real" if prior in ("real", "replay", "corpus", "corpus_replay") else "synthetic",
        adversary=adversary,
        reward_refresh_every=refresh,
        anchor=anchor_kind or ("distill" if anchor > 0 else "none"),
        gamma=anchor,
    )
    if ess_target_frac is not None:
        scheme_cfg.ess_target_frac = ess_target_frac
    if beta_mode is not None:
        scheme_cfg.beta_mode = beta_mode
    if running_window is not None:
        scheme_cfg.running_window = running_window
    if weight_cap is not None:
        scheme_cfg.weight_cap = weight_cap
    if calib_batches is not None:
        scheme_cfg.calib_batches = 4 if tiny else calib_batches
    scheme_cfg.__post_init__()
    learnable_hp_cfg = LearnableHPConfig(phi_lr=phi_lr) if prior == "learnable" else None
    return ExperimentConfig(
        name=name,
        prior=prior,
        reward=reward,
        loss=loss,
        update=update,
        anchor=anchor,
        seeds=seeds,
        model_cfg=model_cfg,
        prior_cfg=prior_cfg,
        training_cfg=training_cfg,
        scheme_cfg=scheme_cfg,
        learnable_hp_cfg=learnable_hp_cfg,
    )


# ---------------------------------------------------------------------------
# Full configs (all seeds, full model, for H100 runs)
# ---------------------------------------------------------------------------

_FULL_SPECS: list[dict] = [
    # -----------------------------------------------------------------
    # Stage 1, The two decisive runs (paper lives or dies here)
    # -----------------------------------------------------------------
    # S1.A Headline: tilt + CRPS + monotone head + LoRA r=16 + GBDT regret
    dict(
        name="headline",
        prior="tabicl",
        reward="regret",
        loss="crps",
        update="round",
        anchor=0.0,
        seeds=[0, 1, 2],
    ),
    # S1.B Uniform control: identical compute, beta=0 → uniform SNIS weights
    # (no tilt). Proves the tilt, not extra compute, drives the gain.
    dict(
        name="uniform_control",
        prior="tabicl",
        reward="regret",  # baseline computed but weights are flat (beta=0)
        loss="crps",
        update="round",
        anchor=0.0,
        seeds=[0, 1, 2],
    ),
    # -----------------------------------------------------------------
    # Stage 0, Pre-flight smoke (few rounds; just checks OOM + timing)
    # -----------------------------------------------------------------
    dict(
        name="stage0_smoke",
        prior="tabicl",
        reward="regret",
        loss="crps",
        update="round",
        anchor=0.0,
    ),
    # -----------------------------------------------------------------
    # Stage 2, Ablations (run only after Stage 1 wins)
    # -----------------------------------------------------------------
    # Reward row (novelty defended):
    #   oracle = floor 0 → g = ℓ_θ (raw-loss / APT-style tilt, no noise-floor cancel)
    dict(
        name="oracle_crps",
        prior="tabicl",
        reward="oracle",
        loss="crps",
        update="round",
        anchor=0.0,
        seeds=[0, 1, 2],
    ),
    #   progress = EMA baseline
    dict(
        name="headline_progress",
        prior="tabicl",
        reward="progress",
        loss="crps",
        update="round",
        anchor=0.0,
        seeds=[0, 1, 2],
    ),
    #   regret_rmse = heuristic RMSE reward (cheap MSE GBDT reference); model
    #   trains on CRPS but the tilt weights on the RMSE gap to the GBDT.
    dict(
        name="headline_rmse",
        prior="tabicl",
        reward="regret_rmse",
        loss="crps",
        update="round",
        anchor=0.0,
        seeds=[0, 1, 2],
    ),
    # Loss row:
    dict(
        name="headline_nll",
        prior="tabicl",
        reward="regret",
        loss="nll",
        update="round",
        anchor=0.0,
    ),
    # Update row (saddle-point variant):
    dict(
        name="headline_saddle",
        prior="tabicl",
        reward="regret",
        loss="crps",
        update="saddle",
        anchor=0.0,
    ),
    # LoRA rank sweep (r=4 under-capacity; r=64 over-capacity):
    dict(
        name="lora_r4",
        prior="tabicl",
        reward="regret",
        loss="crps",
        update="round",
        anchor=0.0,
    ),
    dict(
        name="lora_r64",
        prior="tabicl",
        reward="regret",
        loss="crps",
        update="round",
        anchor=0.0,
    ),
    # Anchor ablation: distillation weight γ=0.1 (anti-forgetting)
    dict(
        name="headline_anchor",
        prior="tabicl",
        reward="regret",
        loss="crps",
        update="round",
        anchor=0.1,
        seeds=[0, 1, 2],
    ),
    # Legacy saddle baseline (classification-era config; kept for ref)
    dict(
        name="saddle_nll",
        prior="tabicl",
        reward="progress",
        loss="nll",
        update="saddle",
        anchor=0.0,
    ),
    # -----------------------------------------------------------------
    # TabPFN-regret method test, tilt vs uniform on synthetic vs real
    # (does up-weighting the datasets where TabPFN beats TabICL help?)
    # -----------------------------------------------------------------
    dict(
        name="tabpfn_synth_tilt",
        prior="tabicl",
        reward="regret_tabpfn",
        loss="crps",
        update="round",
        anchor=0.0,
        seeds=[0, 1, 2],
    ),
    dict(
        name="tabpfn_synth_uniform",
        prior="tabicl",
        reward="regret_tabpfn",
        loss="crps",
        update="round",
        anchor=0.0,
        seeds=[0, 1, 2],
    ),
    dict(
        name="tabpfn_real_tilt",
        prior="real",
        reward="regret_tabpfn",
        loss="crps",
        update="round",
        anchor=0.0,
        seeds=[0, 1, 2],
    ),
    dict(
        name="tabpfn_real_uniform",
        prior="real",
        reward="regret_tabpfn",
        loss="crps",
        update="round",
        anchor=0.0,
        seeds=[0, 1, 2],
    ),
    # -----------------------------------------------------------------
    # D1 reshaping ablation, phi-player on vs frozen (Section 5)
    # -----------------------------------------------------------------
    dict(
        name="reshaping_on",
        prior="learnable",
        reward="regret",
        loss="crps",
        update="saddle",
        anchor=0.0,
        seeds=[0, 1, 2],
        phi_lr=1e-3,
    ),
    dict(
        name="reshaping_off",
        prior="learnable",
        reward="regret",
        loss="crps",
        update="saddle",
        anchor=0.0,
        seeds=[0, 1, 2],
        phi_lr=0.0,
    ),
    # -----------------------------------------------------------------
    # Phase-1 exit gates (spec §3 "Phase 1 exit criteria")
    # G1: lr=0 through the checkpoint path must reproduce released 0.2562.
    # G2: uniform real-data continued training must not hurt the released model.
    # -----------------------------------------------------------------
    dict(
        name="g1_released_lr0",
        prior="real",
        reward="oracle",
        loss="crps",
        update="round",
        anchor=0.0,
        seeds=[0],
        lora_rank=0,
        trainable="full",
        lr=0.0,
        adversary="none",
        max_steps=20,
    ),
    # G1 (LoRA variant): exercises the decoder LoRA wrap. B is zero-initialized,
    # so at lr=0 this must reproduce the released model too (I2).
    dict(
        name="g1_released_lr0_lora",
        prior="real",
        reward="oracle",
        loss="crps",
        update="round",
        anchor=0.0,
        seeds=[0],
        lora_rank=16,
        trainable="auto",
        lr=0.0,
        adversary="none",
        max_steps=20,
    ),
    dict(
        name="g2_uniform_full",
        prior="real",
        reward="oracle",
        loss="crps",
        update="round",
        anchor=0.003,
        seeds=[0, 1, 2],
        lora_rank=0,
        trainable="full",
        lr=1e-6,
        adversary="none",
        anchor_kind="l2sp",
        max_steps=2000,
        lr_schedule="cosine",
        warmup_steps=100,
    ),
    # G2-long: tests whether short (256-row) training contexts erode long-context skill.
    # Longer contexts, upstream fine-tuning lr, and validation on OpenML held-out tasks
    # at a long context with early stopping; the best checkpoint (step 0 included) is kept.
    dict(
        name="g2_long",
        prior="real",
        reward="oracle",
        loss="crps",
        update="round",
        anchor=0.0,
        seeds=[0, 1, 2],
        lora_rank=0,
        trainable="full",
        lr=1e-5,
        adversary="none",
        anchor_kind="l2sp",
        max_steps=2000,
        lr_schedule="cosine",
        warmup_steps=100,
        max_seq_len=1024,
        batch_size=4,
        val_every=100,
        val_seq_len=1024,
        patience=5,
        fast_draw=True,
    ),
    # G2-replay: g2_long's real data mixed 50/50 (per batch) with the synthetic pretraining
    # prior, training LoRA adapters only, to stop the forgetting g2_long showed.
    dict(
        name="g2_replay_lora",
        prior="replay",
        reward="oracle",
        loss="crps",
        update="round",
        anchor=0.0,
        seeds=[0, 1, 2],
        lora_rank=16,
        trainable="lora",
        lr=1e-4,
        adversary="none",
        anchor_kind="l2sp",
        max_steps=2000,
        lr_schedule="cosine",
        warmup_steps=100,
        max_seq_len=1024,
        batch_size=4,
        val_every=100,
        val_seq_len=1024,
        patience=5,
        fast_draw=True,
        synthetic_frac=0.5,
    ),
    # Plan B: the screened, leakage-audited real corpus (experiments/corpus/train_corpus.csv)
    # instead of the 10 suite-335 dev tasks.
    # (1) The recipe that proved non-destructive, on the corpus.
    dict(
        name="g2_corpus_replay_lora",
        prior="corpus_replay",
        reward="oracle",
        loss="crps",
        update="round",
        anchor=0.0,
        seeds=[0, 1, 2],
        lora_rank=16,
        trainable="lora",
        lr=1e-4,
        adversary="none",
        anchor_kind="l2sp",
        max_steps=4000,
        lr_schedule="cosine",
        warmup_steps=100,
        max_seq_len=1024,
        batch_size=4,
        val_every=100,
        val_seq_len=1024,
        patience=8,
        fast_draw=True,
        synthetic_frac=0.5,
    ),
    # Importance-weighting ON arm of the core ablation: identical to g2_corpus_replay_lora
    # (the OFF arm) except the SNIS dataset weights ∝ exp(β·regret), β by the ESS rule,
    # regret = CRPS vs a CatBoost RMSEWithUncertainty reference. Cross-fitting is on in both.
    dict(
        name="g3_corpus_tilt_lora",
        prior="corpus_replay",
        reward="regret",
        loss="crps",
        update="round",
        anchor=0.0,
        seeds=[0, 1, 2],
        lora_rank=16,
        trainable="lora",
        lr=1e-4,
        adversary="reweight",
        anchor_kind="l2sp",
        max_steps=4000,
        lr_schedule="cosine",
        warmup_steps=100,
        max_seq_len=1024,
        batch_size=4,
        val_every=100,
        val_seq_len=1024,
        patience=8,
        fast_draw=True,
        synthetic_frac=0.5,
    ),
    # Milder tilts: at ESS 0.5 the tilt keeps ~2 of 4 datasets per step, in a regime where
    # more data is what helps. Same arm, only the ESS/B target of the β solver changes.
    *[
        dict(
            name=f"g3_corpus_tilt_lora_ess{int(frac * 10):02d}",
            prior="corpus_replay",
            reward="regret",
            loss="crps",
            update="round",
            anchor=0.0,
            seeds=[0, 1, 2],
            lora_rank=16,
            trainable="lora",
            lr=1e-4,
            adversary="reweight",
            anchor_kind="l2sp",
            max_steps=4000,
            lr_schedule="cosine",
            warmup_steps=100,
            max_seq_len=1024,
            batch_size=4,
            val_every=100,
            val_seq_len=1024,
            patience=8,
            fast_draw=True,
            synthetic_frac=0.5,
            ess_target_frac=frac,
        )
        for frac in (0.8, 0.9)
    ],
    # Synthetic post-training (docs/design/2026-09-27-synthetic-oracle-tilt-design.md): the
    # released model on its own synthetic prior, full FT + L2-SP, val on OpenML held-out.
    # Both arms carry oracle draws so their data is identical; only the tilt arm scores them
    # (regret vs the cause-conditional oracle). Short budget run (2026-09-28): 16 draws (the
    # local probe put the regret ~30x above MC noise at M=16), <= 600 steps, patience 3.
    *[
        dict(
            name=name,
            prior=prior,
            reward=reward,
            loss="crps",
            update="round",
            anchor=0.003,
            seeds=seeds,
            lora_rank=0,
            trainable="full",
            lr=1e-6,
            adversary=adversary,
            anchor_kind="l2sp",
            max_steps=600,
            lr_schedule="cosine",
            warmup_steps=100,
            max_seq_len=512,
            batch_size=16,
            val_every=100,
            val_seq_len=1024,
            patience=3,
            fast_draw=True,
            oracle_samples=16,
            **extra,
        )
        for name, prior, reward, adversary, seeds, extra in (
            ("s_synth_uniform_full", "tabicl", "oracle", "none", [0, 1, 2, 3, 4], {}),
            ("s_synth_oracle_tilt_full", "tabicl", "oracle_mc", "reweight", [0, 1, 2], {}),
            # E2 (wrap-up): fixed calibrated beta + running normalizer instead of per-batch SNIS.
            (
                "s_synth_oracle_tilt_rn",
                "tabicl",
                "oracle_mc",
                "reweight",
                [0, 1, 2, 3, 4],
                dict(beta_mode="running", running_window=64, weight_cap=20.0, calib_batches=64),
            ),
            # E3 (wrap-up): RTFM-style settings-level, unanchored tilt over 12 generator cells
            # (9 MLP noise x init + 3 tree by noise, TreeSCM ignores init_std).
            ("s_synth_rtfm_gbdt", "cells", "regret_best", "reshape_family", [0, 1, 2, 3, 4], {}),
            ("s_synth_rtfm_oracle", "cells", "oracle_mc", "reshape_family", [0, 1, 2, 3, 4], {}),
            # E3 control: same base distribution as the two RTFM arms above (one cell per
            # batch, uniform over the 12 cells) but no adversary, so both s_synth_rtfm_gbdt
            # and s_synth_rtfm_oracle are compared against this arm (paired by seed only;
            # the per-cell draw is not identical across arms, unlike the dataset-level tilts).
            ("s_synth_cells_uniform", "cells", "oracle", "none", [0, 1, 2, 3, 4], {}),
        )
    ],
    # (2) Real-TabPFN-style: real data only, full fine-tune, L2-SP 0.003, one dataset per step
    # with a long context (Real-TabPFN: up to 20k rows; here what fits a 24 GB card).
    dict(
        name="g2_corpus_full",
        prior="corpus",
        reward="oracle",
        loss="crps",
        update="round",
        anchor=0.003,
        seeds=[0, 1, 2],
        lora_rank=0,
        trainable="full",
        lr=1e-6,
        adversary="none",
        anchor_kind="l2sp",
        max_steps=4000,
        lr_schedule="cosine",
        warmup_steps=100,
        max_seq_len=4096,
        batch_size=1,
        val_every=100,
        val_seq_len=1024,
        patience=8,
        fast_draw=True,
    ),
]

# Build the CONFIGS dict: full + tiny variants
CONFIGS: dict[str, ExperimentConfig] = {}

for _spec in _FULL_SPECS:
    _name = _spec["name"]
    _seeds = _spec.get("seeds")
    _kwargs = {k: v for k, v in _spec.items() if k not in ("name", "seeds")}

    # Full variant
    CONFIGS[_name] = _make_headline(_name, seeds=_seeds, tiny=False, **_kwargs)

    # Tiny smoke variant
    _tiny_name = f"{_name}_tiny"
    CONFIGS[_tiny_name] = _make_headline(_tiny_name, seeds=[0], tiny=True, **_kwargs)
