from tabzz.interfaces.loss import Loss
from tabzz.losses.crps import CRPSLoss
from tabzz.losses.decoupled import DecoupledLoss
from tabzz.losses.nll import NLLLoss


def make_loss(name: str, **kwargs) -> Loss:
    """Construct a loss by name.

    Args:
        name: "nll", "crps", or "decoupled".
        **kwargs: Forwarded to the loss constructor (e.g. num_quantiles, eta
            for "crps").

    Returns:
        The constructed Loss.

    Raises:
        ValueError: If name is not a registered loss.
    """
    if name == "nll":
        return NLLLoss(**kwargs)
    if name == "crps":
        return CRPSLoss(**kwargs)
    if name == "decoupled":
        return DecoupledLoss(**kwargs)
    raise ValueError(f"Unknown loss '{name}'. Choose from: 'nll', 'crps', 'decoupled'.")
