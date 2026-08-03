# Search Algorithms

This document explains every search algorithm in `src/scaforge/search/`.
All algorithms operate on an `SCAState` object (see `model.py`) and use
differential evaluation via `coverage.delta_for_swap` for the inner loop.

## Overview

The overall search strategy is:

```
Greedy init  →  Simulated Annealing  →  Verify  →  Destroy & Repair  →  N-1?
```

1. **Greedy** builds a valid-or-near-valid starting point quickly.
2. **SA** improves it until `uncovered_count = 0` (a valid SCA is found).
3. **Destroy & Repair** tries to find a valid `SCA(N-1; t, k)` by deleting
   the least-useful row and repairing with SA.  If it succeeds, we repeat
   with `N-1` — this is how we improve the upper bound.

---

## Objective

For fixed (N, t, k), minimise:

    score = W₀ · uncovered_count + W₁ · singleton_count

with W₀ ≫ W₁.  A solution is feasible iff `uncovered_count = 0`.

## 1. Random baseline (`search/random_search.py`)

Generate N random permutations. Sanity check only.

## 2. Greedy constructor (`search/greedy.py`)

Build one row at a time. For each row, sample `num_candidates` random
permutations and keep the one covering the most currently uncovered interactions.

## 3. Simulated annealing (`search/simulated_annealing.py`)

Inner loop: pick random row + random swap (i,j). Compute delta. Accept/reject
by Metropolis criterion with geometric cooling.

Uses **differential evaluation** (`coverage.delta_for_swap`) — O(C(k-1,t-1))
per move rather than O(C(k,t)).

Tunable parameters: `T_init`, `cooling_rate`, `T_min`, `reheat_stagnation`.

## 4. Destroy-and-repair (`search/destroy_repair.py`)

Given a valid SCA(N; t, k), attempt SCA(N-1; t, k):
1. Delete the row with lowest unique-coverage contribution
2. Run SA repair on the N-1 row array
3. Repeat with different row selections until budget exhausted

## 5. Tabu search (`search/tabu.py`)

Maintain a short-term tabu list of recent (row_id, pos_i, pos_j) moves.
At each step, evaluate a pool of candidate moves and pick the best non-tabu one.

## 6. Evolutionary / portfolio search

`search/evolutionary.py`: Population of N-row arrays. Conservative row-subset
recombination + SA repair.

`search/portfolio.py`: Independent parallel SA runs (different seeds) via
`ProcessPoolExecutor`. Returns the best result.

## 7. SAT bridge (`search/sat_bridge.py`)

Stub for future integration with PySAT. Not part of the core search.

## Performance targets

| Milestone | Target |
|-----------|--------|
| P1 | Full verification for t=3, k=10 is instantaneous |
| P2 | Delta evaluation instead of full recompute |
| P3 | ≥ 10⁵ moves/second for t=3 cases |
| P4 | Near-linear scaling with independent worker count |
