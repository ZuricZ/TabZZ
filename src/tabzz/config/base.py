from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    """TabICL model architecture hyperparameters."""

    max_classes: int = 10
    task: str = "classification"  # "classification" | "regression"
    num_quantiles: int = 999  # used only when task == "regression"
    pretrained: bool = False  # load released tabicl-regressor-v2 weights (post-training
    # the real model). When True the architecture comes from the released checkpoint's
    # config — the embed_dim/*_blocks/*_nhead fields below and monotone_head are ignored.
    monotone_head: bool = True  # D2: non-crossing head (False = TabICL's
    # independent-quantile decoder, crossing possible) — for head ablations.
    lora_rank: int = 0  # 0 = disabled; {4, 16, 64} for LoRA
    lora_alpha: float = 16.0  # LoRA scaling (effective scale = alpha/rank)
    lora_stages: list[str] = field(default_factory=lambda: ["icl", "head"])
    trainable: str = "auto"  # "auto"|"lora"|"full"|"head" — auto = lora if lora_rank>0 else full
    embed_dim: int = 128
    col_num_blocks: int = 3
    col_nhead: int = 4
    col_num_inds: int = 128
    row_num_blocks: int = 3
    row_nhead: int = 8
    row_num_cls: int = 4
    icl_num_blocks: int = 12
    icl_nhead: int = 4
    ff_factor: int = 2
    norm_first: bool = True

    @classmethod
    def tiny(cls) -> "ModelConfig":
        """Reduced config for local 4 GB VRAM prototyping.

        Returns:
            ModelConfig sized for a 4 GB VRAM GPU (e.g. RTX 3050 Ti).
        """
        return cls(
            embed_dim=32,
            col_num_blocks=1,
            col_nhead=2,
            col_num_inds=32,
            row_num_blocks=1,
            row_nhead=2,
            row_num_cls=2,
            icl_num_blocks=2,
            icl_nhead=2,
        )


@dataclass
class PriorConfig:
    """Prior (dataset generator) hyperparameters."""

    task: str = "classification"  # "classification" | "regression"
    prior_type: str = "mix_scm"
    batch_size: int = 16
    batch_size_per_gp: int = 4
    min_features: int = 2
    max_features: int = 20
    max_classes: int = 10
    max_seq_len: int = 256
    # RealDataPrior only: draw rows without a full-table shuffle (new random stream).
    fast_draw: bool = False
    # prior="replay" only: probability a batch comes from the synthetic prior.
    synthetic_frac: float = 0.5
    # Synthetic regression only: attach this many oracle re-draws of each target
    # (SyntheticBatch.y_oracle) for the oracle-regret reward. 0 = off.
    oracle_samples: int = 0
    min_train_size: float = 0.1
    max_train_size: float = 0.9
    min_target_std: float = 1e-3  # F7: reject regression datasets with std(y_train) below this.
    # Measured on standardized targets (Reg2Cls and restandardize_by_train both standardize),
    # so catches exact or near-constant targets; raw scale is not observable.
    max_resample: int = 5  # F7: regeneration attempts per degenerate dataset


_LR_SCHEDULES = ("constant", "cosine", "wsd")


@dataclass
class TrainingConfig:
    """Training loop hyperparameters.

    Attributes:
        lr_schedule: "constant" (today's behaviour, no warmup — existing runs
            and tests are unchanged) | "cosine" | "wsd".
        warmup_steps: Linear-warmup steps. Applies only when
            ``lr_schedule != "constant"`` — warmup lets AdamW's moment
            estimates settle before the released weights start moving.
        min_lr_frac: Floor of the decay, as a fraction of the peak lr.
            Annealing to a low (not zero) lr gives the best final eval.
        decay_frac: WSD only — fraction of the steps spent in the final decay.
        val_every: Steps between validation checks on tasks never trained on
            (0 = off). With validation, the best-scoring weights (the starting
            model included) are what the run returns.
        val_batches: Fixed validation batches, drawn once per run.
        val_seq_len: Rows per validation dataset (None = the training length).
            Set it near the eval context length to catch long-context erosion.
        patience: Validation checks without improvement before stopping early
            (0 = run the full budget).
        log_every: Steps between running-mean training-loss log lines.
    """

    seed: int = 42
    max_steps: int = 10_000
    batch_size: int = 16
    lr: float = 1e-4
    gradient_clipping: float = 1.0
    warmup_steps: int = 200
    lr_schedule: str = "constant"
    min_lr_frac: float = 0.0
    decay_frac: float = 0.2
    eval_every: int = 500
    val_every: int = 0
    val_batches: int = 16
    val_seq_len: int | None = None
    patience: int = 0
    log_every: int = 50
    checkpoint_every: int = 1000
    device: str = "cuda"

    def __post_init__(self) -> None:
        if self.lr_schedule not in _LR_SCHEDULES:
            raise ValueError(
                f"TrainingConfig.lr_schedule={self.lr_schedule!r}; allowed: {_LR_SCHEDULES}"
            )


_ADVERSARIES = ("none", "reweight", "reshape_hp", "reshape_family")


@dataclass
class SchemeConfig:
    """Unified training scheme settings (spec F0): three independent axes + loop knobs.

    Attributes:
        init: "scratch" | "released" — starting weights.
        data: "synthetic" | "real".
        adversary: "none" | "reweight" | "reshape_hp" | "reshape_family".
        reward_refresh_every: Fresh batches scored per refresh with a frozen θ
            snapshot; each trains exactly once (audit F1). Forced to 1 for pathwise.
        beta_mode: "ess" (default) | "fixed".
        beta: Inverse temperature when beta_mode == "fixed".
        ess_target_frac: Target ESS / B.
        beta_max: Cap for the ESS β solver.
        weighting: "loss" (weighted mean) | "resample" (draw ∝ w, plain mean).
        cross_fit: Score reward and loss on disjoint query rows (audit F8).
        anchor: "none" | "l2sp" | "distill".
        gamma: Anchor weight.
        anchor_refresh_every: Re-snapshot θ₀ every N steps (0 = never).
        adversary_reset_every: Adversary.reset() every N steps (0 = never; APT-style).
        family_ema: EMA weight for FamilyMixtureAdversary.
        running_window: beta_mode="running" — EMA horizon (batches) of the normalizer Ẑ.
        weight_cap: beta_mode="running" — cap weights at this multiple of uniform (0 = off).
        calib_batches: beta_mode="running" — batches scored once to fix β (ESS target on the pool).
        calib_seed: beta_mode="running" — seed of the calibration draws (independent of the
            training stream).
    """

    init: str = "released"
    data: str = "synthetic"
    adversary: str = "reweight"
    reward_refresh_every: int = 8
    beta_mode: str = "ess"
    beta: float = 1.0
    ess_target_frac: float = 0.5
    beta_max: float = 1e4
    running_window: int = 64
    weight_cap: float = 0.0
    calib_batches: int = 64
    calib_seed: int = 9_999
    weighting: str = "loss"
    cross_fit: bool = True
    anchor: str = "none"
    gamma: float = 0.0
    anchor_refresh_every: int = 0
    adversary_reset_every: int = 0
    family_ema: float = 0.1

    def __post_init__(self) -> None:
        checks = {
            "init": ("scratch", "released"),
            "data": ("synthetic", "real"),
            "adversary": _ADVERSARIES,
            "beta_mode": ("ess", "fixed", "running"),
            "weighting": ("loss", "resample"),
            "anchor": ("none", "l2sp", "distill"),
        }
        for name, allowed in checks.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"SchemeConfig.{name}={getattr(self, name)!r}; allowed: {allowed}")
        if self.reward_refresh_every < 1:
            raise ValueError("reward_refresh_every must be >= 1")
        if self.running_window < 1:
            raise ValueError("running_window must be >= 1")
        if self.calib_batches < 1:
            raise ValueError("calib_batches must be >= 1")


@dataclass
class LearnableHPConfig:
    """Learnable HP prior hyperparameters."""

    phi_lr: float = 1e-3
    kl_scale: float = 1.0  # multiplier on 1/beta for the trust-region KL penalty
    # (shapingobj coefficient is 1/beta; kl_scale=1.0 gives it exactly)
    # Cap on the beta used to scale the KL guard. The ESS solver can return
    # beta as large as 1e4 when the reward spread saturates; dividing the KL
    # term by that would erase the trust region just when it matters most.
    guard_beta_max: float = 10.0
    entropy_weight: float = 0.1
    min_entropy: float = 0.3  # nats; entropy floor for discrete HP distributions
    reparam: bool = False  # Phase B gate — set True to activate DifferentiableMLPSCM
    # joblib workers for MLPSCM generation; >1 speeds up on Linux/fork (not
    # Windows/spawn); forced to 1 when reparam=True.
    n_jobs: int = 1
    joblib_backend: str = (
        "loky"  # "loky" (processes, best on Linux) or "threading" (threads, avoids pickle)
    )
