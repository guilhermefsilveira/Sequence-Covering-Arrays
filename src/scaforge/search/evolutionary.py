"""
Evolutionary / population-based search.

Maintains a population of SCAState objects.
Recombination: copy a random subset of rows from parent A, fill the rest
from parent B based on marginal coverage, then run local SA repair.
"""
from __future__ import annotations
import time
import numpy as np

from ..model import SCAState, SearchConfig
from ..coverage import full_recompute, copy_state, row_unique_coverage
from ..interaction_index import row_covered_interactions, universe_size
from .simulated_annealing import simulated_annealing
from .greedy import greedy_construct


def _marginal_coverage(row: np.ndarray, coverage: np.ndarray, k: int, t: int) -> int:
    iids = row_covered_interactions(row, k, t)
    return int(np.sum(coverage[iids] == 0))


def _recombine(
    parent_a: SCAState,
    parent_b: SCAState,
    rng: np.random.Generator,
    repair_budget: float = 5.0,
    repair_seed: int = 0,
) -> SCAState:
    """Produce a child from two parents via row-subset recombination."""
    t, k, N = parent_a.t, parent_a.k, parent_a.N
    U = universe_size(k, t)

    # Take a random fraction of rows from parent_a
    n_from_a = int(rng.integers(1, N))
    a_indices = rng.choice(N, size=n_from_a, replace=False).tolist()

    child_rows: list[np.ndarray] = [parent_a.rows[i].copy() for i in a_indices]
    current_cov = np.zeros(U, dtype=np.int32)
    for row in child_rows:
        iids = row_covered_interactions(row, k, t)
        np.add.at(current_cov, iids, 1)

    # Fill remaining slots from parent_b by marginal coverage
    b_rows = [parent_b.rows[i].copy() for i in range(N) if i not in set(a_indices)]
    rng.shuffle(b_rows)

    remaining = N - len(child_rows)
    scored = sorted(b_rows, key=lambda r: -_marginal_coverage(r, current_cov, k, t))
    for row in scored[:remaining]:
        child_rows.append(row)
        iids = row_covered_interactions(row, k, t)
        np.add.at(current_cov, iids, 1)

    child_arr = np.array(child_rows, dtype=np.int64)
    child_state = full_recompute(child_arr, t, k)

    # Local repair
    if child_state.uncovered_count > 0:
        child_state = simulated_annealing(
            child_state, budget_seconds=repair_budget, seed=repair_seed
        )
    return child_state


def evolutionary_search(
    t: int,
    k: int,
    N: int,
    budget_seconds: float,
    population_size: int = 8,
    repair_budget: float = 5.0,
    seed: int = 42,
) -> SCAState:
    rng = np.random.default_rng(seed)
    start = time.perf_counter()

    # Initialise population with greedy + SA
    population: list[SCAState] = []
    for i in range(population_size):
        s = rng.integers(2**31)
        init = greedy_construct(t, k, N, np.random.default_rng(int(s)))
        repaired = simulated_annealing(init, budget_seconds=repair_budget, seed=int(s))
        population.append(repaired)

    best = min(population, key=lambda s: s.score())

    while time.perf_counter() - start < budget_seconds:
        if best.uncovered_count == 0:
            break

        # Tournament select two parents
        i, j = rng.choice(len(population), size=2, replace=False).tolist()
        parent_a = population[i]
        parent_b = population[j]

        child = _recombine(
            parent_a, parent_b, rng,
            repair_budget=repair_budget,
            repair_seed=int(rng.integers(2**31)),
        )

        # Replace worst individual
        worst_idx = max(range(len(population)), key=lambda x: population[x].score())
        if child.score() < population[worst_idx].score():
            population[worst_idx] = child

        if child.score() < best.score():
            best = copy_state(child)

    return best
