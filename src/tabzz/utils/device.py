import torch


def get_device() -> torch.device:
    """Return the best available compute device.

    Returns:
        A ``torch.device`` set to ``"cuda"`` if a CUDA-capable GPU is
        available, otherwise ``"cpu"``.
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
