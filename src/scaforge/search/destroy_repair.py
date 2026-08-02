"""
Destroy-and-repair: given a valid SCA(N; t, k), attempt to find SCA(N-1; t, k).

Algorithm:
  1. Choose the row with lowest unique-interaction contribution.
  2. Delete it → now have N-1 rows with some uncovered interactions.
  3. Run repair (SA) on the N-1 row array.
  4. If uncovered_count reaches 0, return the N-1 solution.
  5. Otherwise, try a different row to delete.
"""
from __future__ import annotations
import time
import numpy as np

from ..model import SCAState, SearchConfig
from ..coverage import remove_row, row_unique_coverage, copy_state
from .simulated_annealing import simulated_annealing


def destroy_repair(
    state: SCAState,
    budget_seconds: float,
    sa_budget_fraction: float = 0.9,
    seed: int = 42,
) -> SCAState:
    """
    Attempt to find a valid SCA with one fewer row.
    Returns the best (smallest uncovered) N-1 state found within the budget.
    If a valid N-1 solution is found, returns it immediately.
    """
    assert state.uncovered_count == 0, "destroy_repair requires a valid SCA"

    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    best: SCAState | None = None

    # Order rows by unique coverage (ascending): delete least-unique first
    unique_counts = np.array(
        [row_unique_coverage(state, r) for r in range(state.N)], dtype=np.int64
    )
    deletion_order = np.argsort(unique_counts).tolist()

    trial = 0
    while time.perf_counter() - start < budget_seconds:
        row_to_delete = deletion_order[trial % len(deletion_order)]
        reduced = remove_row(state, row_to_delete)
        trial += 1

        remaining = budget_seconds - (time.perf_counter() - start)
        if remaining <= 0:
            break

        sa_budget = min(remaining * sa_budget_fraction, remaining)
        repaired = simulated_annealing(
            reduced,
            budget_seconds=sa_budget,
            seed=int(rng.integers(2**31)),
        )

        if best is None or repaired.uncovered_count < best.uncovered_count:
            best = repaired

        if best.uncovered_count == 0:
            return best

    return best if best is not None else copy_state(state)


def destroy_repair_config(state: SCAState, config: SearchConfig) -> SCAState:
    return destroy_repair(
        state,
        budget_seconds=config.budget_seconds,
        seed=config.seed,
    )
