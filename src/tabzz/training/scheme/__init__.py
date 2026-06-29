"""Training schemes for Direction 1.

Re-exports keep ``from tabzz.training.scheme import AlternatingScheme`` /
``RoundBasedScheme`` working after the package split:

    alternating   AlternatingScheme — saddle-point game (θ ⇄ φ)
    round_based   RoundBasedScheme  — frozen-regret post-training collapse
"""

from .alternating import AlternatingScheme
from .round_based import RoundBasedScheme

__all__ = ["AlternatingScheme", "RoundBasedScheme"]
