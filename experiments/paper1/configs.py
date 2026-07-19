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
    RoundConfig,
    TiltConfig,
    TrainingConfig,
)


@dataclass
class ExperimentConfig:
    """Full configuration for one paper1 experiment.

    Attributes:
        name: Unique identifier for this config (key in CONFIGS).
        prior: Prior type — "tabicl" (frozen TabICL) or "learnable"
            (LearnableHPPrior).
        reward: Reward signal — "progress" (ProgressBaseline), "regret"
            (RegretBaseline / GBDT reference), or "oracle" (OracleBaseline).
        loss: Loss name passed to ``make_loss`` — "nll" or "crps".
        update: Training scheme — "saddle" (AlternatingScheme) or "round"
            (RoundBasedScheme).
        anchor: Distillation weight γ (0.0 = disabled).
        seeds: List of random seeds to run for this config.
        model_cfg: Model architecture hyperparameters.
        prior_cfg: Prior (dataset generator) hyperparameters.
        training_cfg: Training loop hyperparameters.
        tilt_cfg: Adversarial tilt hyperparameters (None if not used).
        round_cfg: Round-based scheme hyperparameters (None if not used).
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
    tilt_cfg: TiltConfig | None
    round_cfg: RoundConfig | None
    learnable_hp_cfg: LearnableHPConfig | None = None


def _full_model(lora_rank: int = 0, pretrained: bool = False) -> ModelConfig:
    """Return the default full-size model config (cloud H100 runs).

    Args:
        lora_rank: LoRA rank. 0 disables LoRA (pre-training); >0 enables it
            (post-training via RoundBasedScheme).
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


def _round_cfg(anchor: float = 0.0) -> RoundConfig:
    """Return a RoundConfig with the given distillation anchor weight.

    Args:
        anchor: Distillation weight γ (0.0 = disabled).

    Returns:
        RoundConfig with standard post-training hyperparameters.
    """
    return RoundConfig(rounds=10, steps_per_round=100, gamma=anchor)


def _tiny_round_cfg(anchor: float = 0.0) -> RoundConfig:
    """Return a minimal RoundConfig for smoke tests.

    Args:
        anchor: Distillation weight γ (0.0 = disabled).

    Returns:
        RoundConfig with rounds=2 and steps_per_round=10.
    """
    return RoundConfig(rounds=2, steps_per_round=10, gamma=anchor)


def _tilt_cfg(reward: str) -> TiltConfig:
    """Return a TiltConfig for the given reward signal.

    Args:
        reward: One of "progress", "regret", or "oracle".

    Returns:
        TiltConfig with the matching baseline string.
    """
    baseline_map = {
        "progress": "progress",
        "regret": "regret",
        "oracle": "oracle",
    }
    return TiltConfig(baseline=baseline_map[reward])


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
) -> ExperimentConfig:
    """Build one experiment config with sensible defaults.

    Args:
        name: Config identifier.
        prior: "tabicl" or "learnable".
        reward: "progress", "regret", or "oracle".
        loss: "nll" or "crps".
        update: "saddle" or "round".
        anchor: Distillation weight γ.
        seeds: List of random seeds; defaults to [0] for tiny, [0, 1, 2] for full.
        tiny: If True, use tiny model/prior/training/round configs.
        phi_lr: Learning rate for the learnable prior's φ-player (only used
            when prior == "learnable").

    Returns:
        ExperimentConfig for the specified grid cell.
    """
    if seeds is None:
        seeds = [0] if tiny else [0, 1, 2]

    # LoRA rank: round-based uses LoRA; saddle does not.
    # Rank sweep configs override default r=16/4.
    base_name = name.removesuffix("_tiny")
    if "lora_r4" in base_name:
        lora_rank = 4
    elif "lora_r64" in base_name:
        lora_rank = 64
    elif update == "round":
        lora_rank = 4 if tiny else 16
    else:
        lora_rank = 0

    # Round-based post-training starts from the released pretrained model (the whole
    # point of "post-training"); tiny smoke variants stay random (released model is
    # full-size). Saddle/pretraining configs keep the from-scratch model.
    pretrained = update == "round"
    model_cfg = _tiny_model(lora_rank) if tiny else _full_model(lora_rank, pretrained=pretrained)
    prior_cfg = _tiny_prior() if tiny else _full_prior()
    training_cfg = _tiny_training(seeds[0]) if tiny else _full_training(seeds[0])

    tilt_cfg: TiltConfig | None = _tilt_cfg(reward) if update == "saddle" else None

    # uniform_control: beta=0 gives uniform SNIS weights (no tilt).
    # stage0_smoke: very few rounds for OOM/timing pre-flight.
    if update == "round":
        beta = 0.0 if ("uniform_control" in base_name or base_name.endswith("_uniform")) else 1.0
        if "stage0_smoke" in base_name:
            rc = RoundConfig(
                rounds=2 if tiny else 3, steps_per_round=5 if tiny else 20, beta=beta, gamma=anchor
            )
        elif tiny:
            rc = _tiny_round_cfg(anchor)
            rc.beta = beta
        else:
            rc = _round_cfg(anchor)
            rc.beta = beta
        round_cfg: RoundConfig | None = rc
    else:
        round_cfg = None

    learnable_hp_cfg: LearnableHPConfig | None = (
        LearnableHPConfig(phi_lr=phi_lr) if prior == "learnable" else None
    )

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
        tilt_cfg=tilt_cfg,
        round_cfg=round_cfg,
        learnable_hp_cfg=learnable_hp_cfg,
    )


# ---------------------------------------------------------------------------
# Full configs (all seeds, full model — for H100 runs)
# ---------------------------------------------------------------------------

_FULL_SPECS: list[dict] = [
    # -----------------------------------------------------------------
    # Stage 1 — The two decisive runs (paper lives or dies here)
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
    # (no tilt). Proves the tilt — not extra compute — drives the gain.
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
    # Stage 0 — Pre-flight smoke (few rounds; just checks OOM + timing)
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
    # Stage 2 — Ablations (run only after Stage 1 wins)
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
    # Prior ablation: learnable HP prior
    dict(
        name="learnable_crps",
        prior="learnable",
        reward="regret",
        loss="crps",
        update="round",
        anchor=0.0,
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
    # TabPFN-regret method test — tilt vs uniform on synthetic vs real
    # (does up-weighting the datasets where TabPFN beats TabICL help?)
    # -----------------------------------------------------------------
    dict(name="tabpfn_synth_tilt", prior="tabicl", reward="regret_tabpfn",
         loss="crps", update="round", anchor=0.0, seeds=[0, 1, 2]),
    dict(name="tabpfn_synth_uniform", prior="tabicl", reward="regret_tabpfn",
         loss="crps", update="round", anchor=0.0, seeds=[0, 1, 2]),
    dict(name="tabpfn_real_tilt", prior="real", reward="regret_tabpfn",
         loss="crps", update="round", anchor=0.0, seeds=[0, 1, 2]),
    dict(name="tabpfn_real_uniform", prior="real", reward="regret_tabpfn",
         loss="crps", update="round", anchor=0.0, seeds=[0, 1, 2]),
    # -----------------------------------------------------------------
    # D1 reshaping ablation — phi-player on vs frozen (Section 5)
    # -----------------------------------------------------------------
    dict(name="reshaping_on", prior="learnable", reward="regret", loss="crps",
         update="saddle", anchor=0.0, seeds=[0, 1, 2], phi_lr=1e-3),
    dict(name="reshaping_off", prior="learnable", reward="regret", loss="crps",
         update="saddle", anchor=0.0, seeds=[0, 1, 2], phi_lr=0.0),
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
