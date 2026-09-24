import random

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility across all relevant libraries.

    Args:
        seed: Integer seed value to use for all RNGs.
    """
    random.seed(seed)
    np.random.seed(seed & 0xFFFFFFFF)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_globals_from(generator: torch.Generator) -> None:
    """Draw a fresh seed from ``generator`` and stamp it onto every global RNG.

    The vendored TabICL SCM generators read the *global* torch, numpy, and
    Python ``random`` RNGs (see MLPSCM's ``random.randint`` usage) rather than
    accepting a Generator, so reproducibility must be routed through the globals.
    Drawing the seed *from* the generator — instead of its constant
    ``initial_seed()`` — advances the stream, so consecutive calls yield
    different batches while a whole run stays reproducible from the generator's
    original seed. Full reproducibility holds for the MLP/classification paths;
    regression's optional TreeSCM datasets fit sklearn trees with ``n_jobs=-1``
    and remain nondeterministic regardless of seeding.

    Args:
        generator: The per-run torch Generator; consumed (advanced) by one draw.
    """
    seed = int(torch.randint(0, 2**63 - 1, (1,), generator=generator).item())
    torch.manual_seed(seed)
    # numpy and Python's random require a seed in [0, 2**32 - 1]; the torch draw
    # is 63-bit, so mask to the low 32 bits to fit their API.
    seed32 = seed & 0xFFFFFFFF
    np.random.seed(seed32)
    random.seed(seed32)


def seed_all(seed: int) -> None:
    """Seed python ``random``, numpy and torch global RNGs from one integer.

    Used per dataset inside generation workers so a dataset depends only on its
    own seed, not on thread scheduling (audit F14).

    Args:
        seed: Non-negative integer; masked to 32 bits for numpy/random.
    """
    torch.manual_seed(seed)
    np.random.seed(seed & 0xFFFFFFFF)
    random.seed(seed & 0xFFFFFFFF)
