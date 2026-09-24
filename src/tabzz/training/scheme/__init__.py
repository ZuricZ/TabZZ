"""Training schemes for Direction 1.

    unified      TrainingScheme — one loop for every arm (spec F0)
    adversaries  Adversary strategies (none / reweight / reshape_hp / reshape_family)
    anchors      Anti-forgetting anchors (L2SP / quantile distillation)
    build        build_scheme(SchemeConfig, ...) -> TrainingScheme
"""

from .build import build_scheme
from .unified import TrainingScheme

__all__ = ["TrainingScheme", "build_scheme"]
