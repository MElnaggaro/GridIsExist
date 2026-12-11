"""Global random seeding for reproducible experiments..."""

from __future__ import annotations

import os
import random
from typing import Iterable, Sequence

import numpy as np


def set_global_seed(seed: int, deterministic_torch: bool = True) -> int:
    """Seed Python ``random``, NumPy and PyTorch (CPU + CUDA if present).

    Same seed + same config => same results, as far as the libraries and the
    hardware allow (some CUDA kernels are non-deterministic even when seeded).
    """
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch
    except ImportError:  # torch is optional for the tabular / DP agents
        return seed

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_torch:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    return seed


def assert_disjoint_seeds(train_seeds: Iterable[int], eval_seeds: Iterable[int]) -> None:
    """Fail loudly if any training seed is also used for evaluation."""
    overlap = set(int(s) for s in train_seeds) & set(int(s) for s in eval_seeds)
    if overlap:
        raise ValueError(
            f"Training and evaluation seeds must be disjoint, overlap: {sorted(overlap)}"
        )


def make_eval_seeds(start: int, count: int) -> Sequence[int]:
    """Return ``count`` consecutive evaluation seeds starting at ``start``."""
    return list(range(int(start), int(start) + int(count)))