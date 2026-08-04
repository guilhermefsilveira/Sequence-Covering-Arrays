"""Exact large-neighbourhood repair: SCA(N; t, k) → SCA(N-1; t, k).

Repair strategies by deletion count r
--------------------------------------
r = 2 (add 1 row): topological sort on ordering constraints — O(k·|M|·t²),
                   no precomputation needed.
r ≥ 3 (add ≥2 rows): lazy-built global coverage cache (built once, ≈28s for k=8),
                      then CP-SAT (OR-Tools) or greedy set cover.

Deletion selection
------------------
Rows ranked by ascending unique-coverage count; candidate deletion sets
ranked by |M(D)| (ascending) so that easily-repairable deletions are tried first.
"""
from __future__ import annotations
import itertools
import time
from collections import deque
from math import comb, factorial
from typing import Iterator

import numpy as np

from ..model import SCAState
from ..coverage import full_recompute, copy_state, row_unique_coverage
from ..interaction_index import all_subsets, universe_size, row_covered_interactions

_ORTOOLS_AVAILABLE = False
try:
    from ortools.sat.python import cp_model as _cp_model  # type: ignore
    _ORTOOLS_AVAILABLE = True
except ImportError:
    pass


# ---------------------------------------------------------------------------
# Interaction decoding: interaction_id → ordered t-tuple
# ---------------------------------------------------------------------------

def _lehmer_decode(code: int, t: int) -> tuple[int, ...]:
    """Decode a Lehmer rank to a permutation of [0..t-1]."""
    available = list(range(t))
    result: list[int] = []
    for i in range(t):
        f = factorial(t - 1 - i)
        pos = code // f
        code %= f
        result.append(available[pos])
        available.pop(pos)
    return tuple(result)


def _decode_iid(iid: int, t: int, k: int) -> tuple[int, ...]:
    """
    Decode an interaction_id to the ordered t-tuple it represents.
    Returns (e0, e1, ..., e_{t-1}) meaning e0 appears before e1 before ...
    before e_{t-1} in any covering permutation.
    """
    ft = factorial(t)
    subset = all_subsets(k, t)[iid // ft]
    perm_of_ranks = _lehmer_decode(iid % ft, t)
    return tuple(subset[perm_of_ranks[i]] for i in range(t))


# ---------------------------------------------------------------------------
# Single-replacement via topological sort (r = 2)
# ---------------------------------------------------------------------------

def _topo_sort_repair(M: list[int], t: int, k: int) -> tuple[int, ...] | None:
    """
    Find a single permutation of {0,...,k-1} covering all interactions in M.

    Builds the directed constraint graph and runs Kahn's topological sort.
    Any topological order is a valid covering permutation; None means infeasible.
    Complexity: O(|M|·t² + k).
    """
    before: list[set[int]] = [set() for _ in range(k)]
    in_deg: list[int] = [0] * k

    for iid in M:
        ordered = _decode_iid(iid, t, k)
        for i in range(t):
            for j in range(i + 1, t):
                a, b = ordered[i], ordered[j]  # a must come before b
                if b not in before[a]:
                    if a in before[b]:
                        return None  # 2-cycle → infeasible
                    before[a].add(b)
                    in_deg[b] += 1

    q: deque[int] = deque(sorted(v for v in range(k) if in_deg[v] == 0))
    order: list[int] = []
    while q:
        v = q.popleft()
        order.append(v)
        for u in sorted(before[v]):
            in_deg[u] -= 1
            if in_deg[u] == 0:
                q.append(u)

    return tuple(order) if len(order) == k else None  # len < k ⇒ longer cycle


# ---------------------------------------------------------------------------
# Near-miss closure: try 1-row replacement to close a small uncovered gap
# ---------------------------------------------------------------------------

def close_near_miss(
    state: SCAState,
    t: int,
    k: int,
    verbose: bool = False,
) -> SCAState | None:
    """
    Given an *invalid* N-row array with a small number of uncovered interactions,
    try to find a single row replacement that closes the gap.

    For each row i (tried in ascending unique-coverage order):
      - Let M_miss  = uncovered interactions (coverage_count == 0)
      - Let U_i     = interactions uniquely covered by row i (coverage_count == 1)
      - M_miss and U_i are disjoint; their union = what the replacement must cover
      - Use topo-sort to find any permutation covering M_miss ∪ U_i (fast, exact)
      - If found, substitute and verify

    Complexity: O(N × (|M_miss| + |U_i|) × t²) — essentially instant.
    Returns a valid SCA state, or None if no single-row fix exists.
    """
    M_miss: list[int] = [int(iid) for iid in np.where(state.coverage_count == 0)[0]]
    if not M_miss:
        return None  # already valid

    if verbose:
        print(f"[close_near_miss] {len(M_miss)} uncovered interactions, N={state.N}")

    # Try rows with fewest unique interactions first (cheapest target set)
    row_order = sorted(
        range(state.N),
        key=lambda i: int(np.sum(state.coverage_count[state.row_interactions[i]] == 1)),
    )

    for i in row_order:
        U_i: list[int] = [
            int(iid) for iid in state.row_interactions[i]
            if state.coverage_count[int(iid)] == 1
        ]
        target = M_miss + U_i  # disjoint; no cycles possible between the two halves
        p = _topo_sort_repair(target, t, k)
        if p is None:
            continue

        # Build new state with row i replaced by p
        new_rows = [state.rows[j].tolist() for j in range(state.N)]
        new_rows[i] = list(p)
        new_state = full_recompute(np.array(new_rows, dtype=np.int64), t, k)
        if new_state.uncovered_count == 0:
            if verbose:
                print(f"[close_near_miss] *** Found SCA({new_state.N}; {t}, {k}) "
                      f"by replacing row {i}")
            return new_state

    # 2-row replacement: compute the exact set of interactions uncovered after
    # removing rows i and j simultaneously, then use _repair_exact_2 to find 2
    # new permutations covering that set.  Requires the global coverage cache.
    if verbose:
        print(f"[close_near_miss] Single replacement failed; trying pair replacements…")

    _get_coverage(t, k)  # build cache if needed (cheap for small k)

    max_pair_cov = 2 * comb(k, t)

    for rank_i, i in enumerate(row_order):
        for j in row_order[rank_i + 1:]:
            target = _compute_m_after_deletion(state, [i, j])
            if not target:
                # Removing both rows still leaves everything covered → N-2 SCA!
                new_rows = [state.rows[m].tolist() for m in range(state.N)
                            if m not in {i, j}]
                new_state = full_recompute(np.array(new_rows, dtype=np.int64), t, k)
                if new_state.uncovered_count == 0:
                    if verbose:
                        print(f"[close_near_miss] *** SCA({new_state.N}; {t}, {k}) "
                              f"removing rows {i},{j}")
                    return new_state
                continue
            if len(target) > max_pair_cov:
                continue  # impossible for 2 perms to cover

            result = _repair_exact_2(target, t, k)
            if result is None:
                continue

            new_rows = [state.rows[m].tolist() for m in range(state.N)]
            new_rows[i] = list(result[0])
            new_rows[j] = list(result[1] if len(result) > 1 else result[0])
            new_state = full_recompute(np.array(new_rows, dtype=np.int64), t, k)
            if new_state.uncovered_count == 0:
                if verbose:
                    print(f"[close_near_miss] *** SCA({new_state.N}; {t}, {k}) "
                          f"replacing rows {i} and {j}")
                return new_state

    return None
# ---------------------------------------------------------------------------

_COVERAGE_CACHE: dict[tuple[int, int], tuple] = {}


def _get_coverage(t: int, k: int) -> tuple[
    list[tuple[int, ...]],   # all_perms
    list[list[int]],          # iid_to_perm_indices: iid → list of perm indices
]:
    """Return (all_perms, iid_to_perm_indices), building and caching if needed."""
    key = (t, k)
    if key in _COVERAGE_CACHE:
        return _COVERAGE_CACHE[key]  # type: ignore[return-value]

    U = universe_size(k, t)
    all_perms: list[tuple[int, ...]] = []
    iid_to_perm_indices: list[list[int]] = [[] for _ in range(U)]
    row_arr = np.empty(k, dtype=np.int64)

    for perm in itertools.permutations(range(k)):
        idx = len(all_perms)
        all_perms.append(perm)
        row_arr[:] = perm
        for iid in row_covered_interactions(row_arr, k, t):
            iid_to_perm_indices[int(iid)].append(idx)

    _COVERAGE_CACHE[key] = (all_perms, iid_to_perm_indices)
    return _COVERAGE_CACHE[key]  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Multi-replacement repair (r ≥ 3)
# ---------------------------------------------------------------------------

def _build_m_repair_index(
    M: list[int], t: int, k: int
) -> tuple[list[tuple[int, ...]], list[list[int]], list[list[int]]]:
    """Using the global coverage cache, build candidate data for set-cover repair."""
    all_perms, iid_to_perm_indices = _get_coverage(t, k)

    cand_map: dict[int, list[int]] = {}  # perm_idx → positions in M it covers
    for j, iid in enumerate(M):
        for perm_idx in iid_to_perm_indices[iid]:
            if perm_idx not in cand_map:
                cand_map[perm_idx] = []
            cand_map[perm_idx].append(j)

    candidate_perms: list[tuple[int, ...]] = []
    cand_covers: list[list[int]] = []
    m_covered_by: list[list[int]] = [[] for _ in range(len(M))]

    for perm_idx, hits in cand_map.items():
        ci = len(candidate_perms)
        candidate_perms.append(all_perms[perm_idx])
        cand_covers.append(hits)
        for j in hits:
            m_covered_by[j].append(ci)

    return candidate_perms, cand_covers, m_covered_by


def _repair_cpsat(
    M: list[int], t: int, k: int, max_new_rows: int, time_limit: float
) -> list[tuple[int, ...]] | None:
    candidate_perms, cand_covers, m_covered_by = _build_m_repair_index(M, t, k)
    if not candidate_perms:
        return None
    model = _cp_model.CpModel()
    x = [model.NewBoolVar(f"y{i}") for i in range(len(candidate_perms))]
    for j, covering in enumerate(m_covered_by):
        if not covering:
            return None
        model.AddBoolOr([x[i] for i in covering])
    model.Add(sum(x) <= max_new_rows)
    model.Minimize(sum(x))
    solver = _cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    status = solver.Solve(model)
    if status in (_cp_model.OPTIMAL, _cp_model.FEASIBLE):
        return [candidate_perms[i] for i in range(len(candidate_perms)) if solver.Value(x[i])]
    return None


def _repair_greedy(
    M: list[int], t: int, k: int, max_new_rows: int
) -> list[tuple[int, ...]] | None:
    candidate_perms, cand_covers, m_covered_by = _build_m_repair_index(M, t, k)
    if not candidate_perms:
        return None
    uncovered = set(range(len(M)))
    chosen: list[tuple[int, ...]] = []
    while uncovered and len(chosen) < max_new_rows:
        best = max(
            range(len(candidate_perms)),
            key=lambda i: sum(1 for j in cand_covers[i] if j in uncovered),
        )
        hits = set(cand_covers[best]) & uncovered
        if not hits:
            break
        uncovered -= hits
        chosen.append(candidate_perms[best])
    return chosen if not uncovered else None


def _repair_exact_2(M: list[int], t: int, k: int) -> list[tuple[int, ...]] | None:
    """
    Exact 2-cover: find (p1, p2) from all k! permutations that together cover
    every interaction in M.  Returns None iff provably infeasible.

    Algorithm:
    1. Pick the most-constrained interaction m_min (fewest covering perms).
       Any solution must have at least one of (p1, p2) covering m_min.
    2. For each candidate i that covers m_min:
       a. remaining = M - covered_by(i)
       b. Skip if len(remaining) > C(k,t): impossible for one perm to cover.
       c. Find j = intersection of m_covered_by[m] for all m in remaining.
          (sorted smallest-first for fast pruning)
    3. Return first found pair, or None.
    """
    candidate_perms, cand_covers, m_covered_by = _build_m_repair_index(M, t, k)
    n = len(M)
    if not candidate_perms:
        return None

    # Quick feasibility check: every interaction must be coverable
    for j in range(n):
        if not m_covered_by[j]:
            return None

    max_perm_coverage = comb(k, t)   # C(k,t): max interactions a single perm covers

    # Find most-constrained interaction
    m_min = min(range(n), key=lambda j: len(m_covered_by[j]))

    # Build frozensets once for fast intersection
    m_cb_fs: list[frozenset[int]] = [frozenset(cb) for cb in m_covered_by]
    cov_sets: list[frozenset[int]] = [frozenset(cov) for cov in cand_covers]
    all_pos = frozenset(range(n))

    for i in m_covered_by[m_min]:
        remaining = all_pos - cov_sets[i]
        if not remaining:
            return [candidate_perms[i]]   # single perm is enough
        if len(remaining) > max_perm_coverage:
            continue   # impossible for one perm to cover

        # Intersection of m_cb_fs[m] for m in remaining (smallest set first)
        rem_sorted = sorted(remaining, key=lambda m: len(m_covered_by[m]))
        j_cands: frozenset[int] = m_cb_fs[rem_sorted[0]]
        for m in rem_sorted[1:]:
            j_cands = j_cands & m_cb_fs[m]
            if not j_cands:
                break

        if j_cands:
            j = next(iter(j_cands))
            return [candidate_perms[i], candidate_perms[j]]

    return None


def _find_repair(
    M: list[int], t: int, k: int, max_new_rows: int, time_limit: float
) -> list[tuple[int, ...]] | None:
    """Dispatch to the right repair strategy based on max_new_rows."""
    if not M:
        return []
    if -(-len(M) // comb(k, t)) > max_new_rows:  # trivial infeasibility bound
        return None
    if max_new_rows == 1:
        perm = _topo_sort_repair(M, t, k)
        return [perm] if perm is not None else None
    if max_new_rows == 2:
        # Try exact 2-cover first (no OR-Tools needed)
        result = _repair_exact_2(M, t, k)
        if result is not None:
            return result
        return None   # exact: if _repair_exact_2 returns None, no 2-cover exists
    if _ORTOOLS_AVAILABLE:
        result = _repair_cpsat(M, t, k, max_new_rows, time_limit)
        if result is not None:
            return result
    return _repair_greedy(M, t, k, max_new_rows)

def _compute_m_after_deletion(state: SCAState, rows_to_delete: list[int]) -> list[int]:
    """Interactions that become uncovered after removing the given row indices."""
    temp_count = state.coverage_count.copy()
    for r in rows_to_delete:
        for iid in state.row_interactions[r]:
            temp_count[iid] -= 1
    return [int(iid) for iid in np.where(temp_count == 0)[0]]


def _candidate_deletion_sets(
    state: SCAState, r: int, top_k: int = 20
) -> Iterator[list[int]]:
    """
    Generate candidate deletion sets of size r, prioritized by ascending |M(D)|.
    Restricts candidates to the top_k rows with lowest unique-coverage count.

    For small r (few total combinations): pre-sort all by |M| for best ordering.
    For large r: yield in natural combination order to avoid O(C(top_k, r)) overhead.
    """
    unique_counts = np.array(
        [row_unique_coverage(state, row) for row in range(state.N)], dtype=np.int64
    )
    top_rows = np.argsort(unique_counts)[:top_k].tolist()

    combos = list(itertools.combinations(top_rows, r))
    # Pre-sort by |M| so the easiest-to-repair deletion sets are tried first.
    # Threshold: 50 000 keeps pre-sort time under ~5 s for any practical k.
    if len(combos) <= 50_000:
        scored: list[tuple[int, tuple[int, ...]]] = []
        for combo in combos:
            M = _compute_m_after_deletion(state, list(combo))
            scored.append((len(M), combo))
        scored.sort()
        for _, combo in scored:
            yield list(combo)
    else:
        for combo in combos:
            yield list(combo)


# ---------------------------------------------------------------------------
# Main function
# ---------------------------------------------------------------------------

def exact_repair(
    state: SCAState,
    budget_seconds: float,
    max_delete: int = 5,
    top_k_rows: int = 20,
    verbose: bool = False,
    seed: int = 42,
) -> SCAState:
    """
    Attempt to reduce a valid SCA(N; t, k) to SCA(N-1; t, k) by exact repair.

    For r = 2, 3, ..., max_delete:
      - Enumerate promising r-row deletion sets.
      - For each deletion set D, compute M = newly-uncovered interactions.
      - Solve: can M be covered by r-1 new permutations?
      - If yes, return the (N-1)-row array.

    Returns the original state unchanged if no improvement is found.
    """
    assert state.uncovered_count == 0, "exact_repair requires a valid SCA"

    start = time.perf_counter()
    t, k = state.t, state.k
    # No fixed attempt cap — run until budget exhausted.  For small k (e.g. k=7)
    # each attempt is <1 ms so we can check all C(N,r) deletion sets within
    # the budget.  For large k (e.g. k=8) the budget check inside the loop
    # naturally limits the search.
    max_attempts: dict[int, int] = {}   # unused; kept for type consistency

    for r in range(2, max_delete + 1):
        elapsed = time.perf_counter() - start
        if elapsed >= budget_seconds:
            break

        max_new = r - 1
        per_r_budget = (budget_seconds - elapsed) / (max_delete - r + 1)

        # r >= 3 requires the global coverage cache; build it proactively
        if r >= 3 and (t, k) not in _COVERAGE_CACHE:
            if verbose:
                print(f"[exact_repair] Building global coverage cache (t={t}, k={k})...")
            t_cache = time.perf_counter()
            _get_coverage(t, k)
            if verbose:
                print(f"[exact_repair] Cache built in {time.perf_counter() - t_cache:.1f}s")

        if verbose:
            print(f"[exact_repair] r={r}: delete {r}, add {max_new}")

        for attempt, D in enumerate(_candidate_deletion_sets(state, r, top_k=top_k_rows)):
            if time.perf_counter() - start >= budget_seconds:
                break
            # (no fixed attempt cap — rely on budget check above)

            M = _compute_m_after_deletion(state, D)
            if M and -(-len(M) // comb(k, t)) > max_new:
                continue

            repair_budget = min(
                per_r_budget * 0.5,
                budget_seconds - (time.perf_counter() - start) - 0.1,
            )
            if repair_budget <= 0:
                break

            new_perms = _find_repair(M, t, k, max_new, repair_budget)
            if new_perms is None:
                continue

            del_set = set(D)
            kept = [state.rows[i].tolist() for i in range(state.N) if i not in del_set]
            new_state = full_recompute(
                np.array(kept + [list(p) for p in new_perms], dtype=np.int64), t, k
            )

            if new_state.uncovered_count == 0:
                if verbose:
                    print(f"[exact_repair] *** SCA({new_state.N}; {t}, {k}) found")
                return new_state

    return copy_state(state)


def exact_repair_config(state: SCAState, budget_seconds: float, seed: int = 42) -> SCAState:
    return exact_repair(state, budget_seconds=budget_seconds, seed=seed)
