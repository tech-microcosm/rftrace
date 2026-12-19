"""Seeded random number generation: the single randomness source for generators."""

from __future__ import annotations

import numpy as np


def make_rng(seed: int) -> np.random.Generator:
    """``numpy.random.Generator(PCG64(seed))`` for a non-negative integer seed."""
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    return np.random.Generator(np.random.PCG64(int(seed)))
