import os
import random

import numpy as np
import torch


def seed_worker(worker_id):
    """Seed Python and NumPy from the PyTorch worker-specific seed."""
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def set_reproducible(seed):
    """Seed supported RNGs and require deterministic PyTorch operations."""
    if not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("The reproducibility seed must be an integer from 0 to 2**32 - 1.")

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
