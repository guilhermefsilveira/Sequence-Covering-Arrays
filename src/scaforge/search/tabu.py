"""
Tabu search: SA-like local search with a short-term memory that forbids
recently visited (row, pos_i, pos_j) moves.
"""
from __future__ import annotations
import time
from collections import deque
import numpy as np

from ..model import SCAState, SearchConfig
from ..coverage import delta_for_swap, apply_swap, copy_state

_W0 = 1.0
_W1 = 0.001


def tabu_search(
    state: SCAState,
    budget_seconds: float,
    tabu_tenure: int = 20,
    seed: int = 42,
    num_neighbours: int = 50,
) -> SCAState:
    """
    Tabu search over single-row swap moves.
    Maintains a tabu list of recently visited (row_id, pos_i, pos_j) triples.
    """
    rng = np.random.default_rng(seed)
    state = copy_state(state)
    best = copy_state(state)
    tabu: deque[tuple[int, int, int]] = deque(maxlen=tabu_tenure)
    start = time.perf_counter()

    while time.perf_counter() - start < budget_seconds:
        if state.uncovered_count == 0:
            break

        # Generate a pool of candidate moves
        best_move = None
        best_score_delta = float("inf")

        for _ in range(num_neighbours):
            row_id = int(rng.integers(state.N))
            pos_i = int(rng.integers(state.k))
            pos_j = int(rng.integers(state.k - 1))
            if pos_j >= pos_i:
                pos_j += 1

            move = (row_id, pos_i, pos_j)
            if move in tabu:
                continue

            delta = delta_for_swap(state, row_id, pos_i, pos_j)
            sd = _W0 * delta.delta_uncovered + _W1 * delta.delta_singletons

            if sd < best_score_delta:
                best_score_delta = sd
                best_move = (move, delta)

        if best_move is None:
            # All sampled moves are tabu; pick one at random
            row_id = int(rng.integers(state.N))
            pos_i = int(rng.integers(state.k))
            pos_j = int(rng.integers(state.k - 1))
            if pos_j >= pos_i:
                pos_j += 1
            best_move = ((row_id, pos_i, pos_j), delta_for_swap(state, row_id, pos_i, pos_j))

        move, delta = best_move
        row_id, pos_i, pos_j = move
        apply_swap(state, row_id, pos_i, pos_j, delta)
        tabu.append(move)

        if state.uncovered_count < best.uncovered_count or (
            state.uncovered_count == best.uncovered_count
            and state.singleton_count < best.singleton_count
        ):
            best = copy_state(state)

    return best
