"""
Portfolio / multi-start parallel search.

Runs multiple independent SA workers (different seeds) via
multiprocessing.Pool and returns the best result.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from ..coverage import full_recompute
from ..model import SCAState
from .greedy import greedy_construct
from .simulated_annealing import simulated_annealing


def _worker(args: tuple) -> tuple[int, int, list]:
    """Worker function: construct + SA, return (uncovered, singletons, rows_list)."""
    t, k, N, budget, seed, num_greedy_candidates, T_init, cooling_rate = args
    rng = np.random.default_rng(seed)
    init = greedy_construct(t, k, N, rng, num_candidates=num_greedy_candidates)
    result = simulated_annealing(
        init,
        budget_seconds=budget,
        T_init=T_init,
        cooling_rate=cooling_rate,
        seed=seed,
    )
    return (result.uncovered_count, result.singleton_count, result.rows.tolist())


def portfolio_search(
    t: int,
    k: int,
    N: int,
    budget_seconds: float,
    workers: int = 4,
    base_seed: int = 42,
    num_greedy_candidates: int = 50,
    T_init: float = 1.0,
    cooling_rate: float = 0.9999,
) -> SCAState:
    """
    Run `workers` independent SA runs and return the best result.
    Uses process-level parallelism.
    """
    if workers < 1:
        raise ValueError("workers must be at least 1")

    seeds = [base_seed + i * 1000 for i in range(workers)]
    per_worker_budget = budget_seconds  # all run concurrently

    best_uncovered = int(1e9)
    best_singletons = int(1e9)
    best_rows = None

    args_list = [
        (
            t, k, N, per_worker_budget, s, num_greedy_candidates,
            T_init, cooling_rate,
        )
        for s in seeds
    ]

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_worker, args): args for args in args_list}
        for future in as_completed(futures):
            try:
                uncovered, singletons, rows_list = future.result()
                if uncovered < best_uncovered or (
                    uncovered == best_uncovered
                    and singletons < best_singletons
                ):
                    best_uncovered = uncovered
                    best_singletons = singletons
                    best_rows = rows_list
                    if best_uncovered == 0:
                        # Cancel remaining work
                        for f in futures:
                            f.cancel()
                        break
            except Exception:
                pass

    if best_rows is None:
        rng = np.random.default_rng(base_seed)
        return greedy_construct(t, k, N, rng, num_candidates=num_greedy_candidates)

    return full_recompute(np.array(best_rows, dtype=np.int64), t, k)
