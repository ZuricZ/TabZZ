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
    min_train_size: float = 0.1
    max_train_size: float = 0.9


@dataclass
class TrainingConfig:
    """Training loop hyperparameters."""

    seed: int = 42
    max_steps: int = 10_000
    batch_size: int = 16
    lr: float = 1e-4
    gradient_clipping: float = 1.0
    warmup_steps: int = 200
    eval_every: int = 500
    checkpoint_every: int = 1000
    device: str = "cuda"


@dataclass
class TiltConfig:
    """Direction 1 adversarial tilt hyperparameters."""

    beta: float = 1.0
    baseline: str = "surrogate"  # "surrogate" | "progress" | "regret" | "oracle"
    phi_steps_per_theta_step: int = 1
    kl_budget: float | None = None  # if set, beta is solved from epsilon
    beta_mode: str = "fixed"  # "fixed" | "ess" — how beta is determined each step
    ess_target_frac: float = 0.5  # target ESS / B when beta_mode == "ess"
    stop_grad: bool = True  # if False, phi sees fresh theta gradient during phi step
    reference_refresh_every: int = 1  # resample batch + recompute the (expensive)
    # reference/weights every N steps; reuse the cached weighted batch in between.
    # 1 = recompute every step. Ignored (forced to 1) when the prior is in reparam
    # mode, since the pathwise graph cannot be reused across steps.


@dataclass
class RoundConfig:
    """Round-based post-training scheme hyperparameters."""

    rounds: int = 10
    steps_per_round: int = 100
    beta: float = 1.0
    beta_mode: str = "fixed"  # "fixed" | "ess"
    ess_target_frac: float = 0.5
    gamma: float = 0.0  # distillation anchor weight (0 = disabled)
    refresh_reference: bool = False  # if True, reset θ₀ checkpoint each round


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
    """

    init: str = "released"
    data: str = "synthetic"
    adversary: str = "reweight"
    reward_refresh_every: int = 8
    beta_mode: str = "ess"
    beta: float = 1.0
    ess_target_frac: float = 0.5
    beta_max: float = 1e4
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
            "beta_mode": ("ess", "fixed"),
            "weighting": ("loss", "resample"),
            "anchor": ("none", "l2sp", "distill"),
        }
        for name, allowed in checks.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"SchemeConfig.{name}={getattr(self, name)!r}; allowed: {allowed}")
        if self.reward_refresh_every < 1:
            raise ValueError("reward_refresh_every must be >= 1")


@dataclass
class LearnableHPConfig:
    """Learnable HP prior hyperparameters."""

    phi_lr: float = 1e-3
    kl_scale: float = 1.0  # multiplier on 1/beta for the trust-region KL penalty
    # (shapingobj coefficient is 1/beta; kl_scale=1.0 gives it exactly)
    entropy_weight: float = 0.1
    min_entropy: float = 0.3  # nats; entropy floor for discrete HP distributions
    reparam: bool = False  # Phase B gate — set True to activate DifferentiableMLPSCM
    # joblib workers for MLPSCM generation; >1 speeds up on Linux/fork (not
    # Windows/spawn); forced to 1 when reparam=True.
    n_jobs: int = 1
    joblib_backend: str = (
        "loky"  # "loky" (processes, best on Linux) or "threading" (threads, avoids pickle)
    )
