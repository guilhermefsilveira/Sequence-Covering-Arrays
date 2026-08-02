"""Greedy constructive baseline for SCA."""
from __future__ import annotations
import numpy as np
from math import comb

from ..model import SCAState, SearchConfig
from ..coverage import full_recompute
from ..interaction_index import row_covered_interactions, universe_size


def greedy_construct(
    t: int,
    k: int,
    N: int,
    rng: np.random.Generator,
    num_candidates: int = 50,
) -> SCAState:
    """
    Build an N-row array one row at a time.
    For each new row, generate `num_candidates` random permutations and
    keep the one that covers the most currently uncovered interactions.
    """
    U = universe_size(k, t)
    coverage = np.zeros(U, dtype=np.int32)
    rows: list[np.ndarray] = []

    for _ in range(N):
        best_row: np.ndarray | None = None
        best_gain = -1

        for _ in range(num_candidates):
            candidate = rng.permutation(k).astype(np.int64)
            iids = row_covered_interactions(candidate, k, t)
            gain = int(np.sum(coverage[iids] == 0))
            if gain > best_gain:
                best_gain = gain
                best_row = candidate.copy()

        assert best_row is not None
        rows.append(best_row)
        iids = row_covered_interactions(best_row, k, t)
        np.add.at(coverage, iids, 1)

    return full_recompute(np.array(rows, dtype=np.int64), t, k)


def greedy_construct_config(config: SearchConfig) -> SCAState:
    rng = np.random.default_rng(config.seed)
    return greedy_construct(
        config.t, config.k, config.N, rng,
        num_candidates=config.num_greedy_candidates,
    )
