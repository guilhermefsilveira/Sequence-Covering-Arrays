"""Random baseline search."""
from __future__ import annotations
import numpy as np

from ..model import SCAState, SearchConfig
from ..coverage import full_recompute


def random_construct(t: int, k: int, N: int, rng: np.random.Generator) -> SCAState:
    """Build N random permutation rows."""
    rows = np.array([rng.permutation(k) for _ in range(N)], dtype=np.int64)
    return full_recompute(rows, t, k)


def random_construct_config(config: SearchConfig) -> SCAState:
    rng = np.random.default_rng(config.seed)
    return random_construct(config.t, config.k, config.N, rng)
