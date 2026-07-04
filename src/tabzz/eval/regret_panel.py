"""Regret-vs-reference panel for the post-training evaluation (paper, "Experiments": the regret panel)."""

from torch import Tensor


def compute_regret_panel(
    model_losses_before: Tensor,
    model_losses_after: Tensor,
    reference_scores: Tensor,
) -> dict[str, float]:
    """Compute the headline regret panel from pre-computed per-dataset losses.

    Regret g = ℓ_θ − ℓ★ (clamped to 0). The panel shows:
    - mean regret before/after post-training
    - regret reduction (the headline number)
    - fraction of datasets where post-training improved regret

    Args:
        model_losses_before: Per-dataset loss before post-training, shape (N,).
        model_losses_after: Per-dataset loss after post-training, shape (N,).
        reference_scores: Per-dataset reference loss ℓ★, shape (N,).

    Returns:
        Dict with keys: "regret_before", "regret_after", "regret_reduction",
        "frac_improved", "mean_loss_before", "mean_loss_after".
    """
    g_before = (model_losses_before - reference_scores).clamp(min=0.0)
    g_after = (model_losses_after - reference_scores).clamp(min=0.0)
    return {
        "regret_before": float(g_before.mean()),
        "regret_after": float(g_after.mean()),
        "regret_reduction": float((g_before - g_after).mean()),
        "frac_improved": float((g_after < g_before).float().mean()),
        "mean_loss_before": float(model_losses_before.mean()),
        "mean_loss_after": float(model_losses_after.mean()),
    }
