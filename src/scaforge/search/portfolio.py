"""
Portfolio / multi-start parallel search.

Runs multiple independent SA workers (different seeds) via
multiprocessing.Pool and returns the best result.
"""
from __future__ import annotations
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

from ..model import SCAState, SearchConfig
from ..coverage import full_recompute, copy_state
from .greedy import greedy_construct
from .simulated_annealing import simulated_annealing


def _worker(args: tuple) -> tuple[int, int, list]:
    """Worker function: construct + SA, return (uncovered, singletons, rows_list)."""
    t, k, N, budget, seed, num_greedy_candidates = args
    rng = np.random.default_rng(seed)
    init = greedy_construct(t, k, N, rng, num_candidates=num_greedy_candidates)
    result = simulated_annealing(init, budget_seconds=budget, seed=seed)
    return (result.uncovered_count, result.singleton_count, result.rows.tolist())


def portfolio_search(
    t: int,
    k: int,
    N: int,
    budget_seconds: float,
    workers: int = 4,
    base_seed: int = 42,
    num_greedy_candidates: int = 50,
) -> SCAState:
    """
    Run `workers` independent SA runs and return the best result.
    Uses process-level parallelism.
    """
    seeds = [base_seed + i * 1000 for i in range(workers)]
    per_worker_budget = budget_seconds  # all run concurrently

    best_uncovered = int(1e9)
    best_rows = None

    args_list = [
        (t, k, N, per_worker_budget, s, num_greedy_candidates)
        for s in seeds
    ]

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_worker, args): args for args in args_list}
        for future in as_completed(futures):
            try:
                uncovered, singletons, rows_list = future.result()
                if uncovered < best_uncovered or (
                    uncovered == best_uncovered
                    and (best_rows is None or singletons < _count_singletons(rows_list, t, k))
                ):
                    best_uncovered = uncovered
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


def _count_singletons(rows_list: list, t: int, k: int) -> int:
    from ..interaction_index import row_covered_interactions, universe_size
    rows = np.array(rows_list, dtype=np.int64)
    from math import comb as _comb
    U = universe_size(k, t)
    cov = np.zeros(U, dtype=np.int32)
    for r in rows:
        iids = row_covered_interactions(r, k, t)
        np.add.at(cov, iids, 1)
    return int(np.sum(cov == 1))
