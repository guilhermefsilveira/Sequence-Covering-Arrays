"""
Simulated annealing search for SCAs.

Uses differential evaluation (delta_for_swap / apply_swap / rollback_swap)
for the inner loop.

Score: W0 * uncovered_count + W1 * singleton_count  (minimise)
"""
from __future__ import annotations
import math
import time
import numpy as np

from ..model import SCAState, SearchConfig
from ..coverage import delta_for_swap, apply_swap, rollback_swap, copy_state

_W0 = 1.0      # weight for uncovered interactions (dominant)
_W1 = 0.001    # weight for singletons (tiebreaker)


def simulated_annealing(
    state: SCAState,
    budget_seconds: float,
    T_init: float = 1.0,
    cooling_rate: float = 0.9999,
    T_min: float = 1e-6,
    reheat_stagnation: int = 100_000,
    seed: int = 42,
) -> SCAState:
    """
    Run simulated annealing on a mutable copy of `state`.
    Returns the best state encountered.
    """
    rng = np.random.default_rng(seed)
    T = T_init
    state = copy_state(state)   # work on a copy
    best = copy_state(state)

    stagnation = 0
    start = time.perf_counter()

    while True:
        elapsed = time.perf_counter() - start
        if elapsed >= budget_seconds:
            break
        if state.uncovered_count == 0:
            break

        row_id = int(rng.integers(state.N))
        # Pick two distinct positions
        pos_i = int(rng.integers(state.k))
        pos_j = int(rng.integers(state.k - 1))
        if pos_j >= pos_i:
            pos_j += 1

        delta = delta_for_swap(state, row_id, pos_i, pos_j)
        score_delta = _W0 * delta.delta_uncovered + _W1 * delta.delta_singletons

        if score_delta <= 0.0 or rng.random() < math.exp(-score_delta / max(T, 1e-12)):
            apply_swap(state, row_id, pos_i, pos_j, delta)
            if state.uncovered_count < best.uncovered_count or (
                state.uncovered_count == best.uncovered_count
                and state.singleton_count < best.singleton_count
            ):
                best = copy_state(state)
                stagnation = 0
            else:
                stagnation += 1
        else:
            stagnation += 1

        T = max(T * cooling_rate, T_min)

        if stagnation >= reheat_stagnation:
            T = T_init * 0.5
            stagnation = 0

    return best


def simulated_annealing_config(
    state: SCAState, config: SearchConfig
) -> SCAState:
    return simulated_annealing(
        state,
        budget_seconds=config.budget_seconds,
        T_init=config.T_init,
        cooling_rate=config.cooling_rate,
        seed=config.seed,
    )
