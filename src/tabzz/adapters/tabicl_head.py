from tabzz.losses.monotone_head import MonotoneQuantileHead
from tabzz.losses.decoupled_head import DecoupledHead

# vendored TabICL is reached only here, never edited (Adapter seam).


def install_monotone_head(module) -> None:
    """Replace TabICL's independent-quantile decoder with the monotone head.

    TabICL's `ICLearning.decoder` is an `nn.Sequential(Linear(d_model, 2*d_model),
    GELU, Linear(2*d_model, num_quantiles))` that emits independent (crossable)
    quantiles. This swaps it in-place for `MonotoneQuantileHead`, which is
    non-crossing by construction. The new head is placed on the module's device.

    Args:
        module: A TabICL `nn.Module` built with `max_classes=0` (regression).

    Raises:
        ValueError: If the module is not in regression mode (no quantile decoder).
    """
    if getattr(module, "max_classes", None) != 0:
        raise ValueError("install_monotone_head requires a regression TabICL (max_classes=0)")
    decoder = module.icl_predictor.decoder
    d_model = decoder[0].in_features
    num_quantiles = decoder[-1].out_features
    device = next(module.parameters()).device
    module.icl_predictor.decoder = MonotoneQuantileHead(d_model, num_quantiles).to(device)


def install_decoupled_head(module) -> None:
    """Replace TabICL's quantile decoder with a DecoupledHead (signal + noise).

    Mirrors `install_monotone_head` but installs two monotone quantile heads
    whose outputs are concatenated to (B, T, 2*num_quantiles). The decoupled
    model is training-only — the InferenceManager path is not supported.

    Args:
        module: A TabICL `nn.Module` built with `max_classes=0` (regression).

    Raises:
        ValueError: If the module is not in regression mode (no quantile decoder).
    """
    if getattr(module, "max_classes", None) != 0:
        raise ValueError("install_decoupled_head requires a regression TabICL (max_classes=0)")
    decoder = module.icl_predictor.decoder
    d_model = decoder[0].in_features
    num_quantiles = decoder[-1].out_features
    device = next(module.parameters()).device
    module.icl_predictor.decoder = DecoupledHead(d_model, num_quantiles).to(device)
