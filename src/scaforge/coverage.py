"""
Coverage state management: full recompute, differential swap evaluation,
apply and rollback.

Correctness invariant:
  For every row r and every subset index s:
    row_interactions[r, s] == compute_interaction_id(subsets[s], row_inv[r], t)

  And:
    coverage_count[iid] == sum(row_interactions[r, :] == iid for r in range(N))
"""
from __future__ import annotations
from math import comb
import numpy as np

from .model import SCAState, SwapDelta
from .interaction_index import (
    all_subsets,
    universe_size,
    row_covered_interactions,
    symbol_to_subset_indices,
    compute_interaction_id,
)


# ---------------------------------------------------------------------------
# Full recompute (authoritative, used for initialisation and regression tests)
# ---------------------------------------------------------------------------

def full_recompute(rows: np.ndarray, t: int, k: int) -> SCAState:
    """Build a complete SCAState from scratch given an array of rows."""
    rows = np.asarray(rows, dtype=np.int64)
    N = len(rows)
    num_subsets = comb(k, t)
    U = universe_size(k, t)

    row_inv = np.zeros((N, k), dtype=np.int64)
    row_interactions = np.zeros((N, num_subsets), dtype=np.int64)
    coverage_count = np.zeros(U, dtype=np.int32)

    for r in range(N):
        row_inv[r] = np.argsort(rows[r])
        iids = row_covered_interactions(rows[r], k, t)
        row_interactions[r] = iids
        np.add.at(coverage_count, iids, 1)

    uncovered_count = int(np.sum(coverage_count == 0))
    singleton_count = int(np.sum(coverage_count == 1))

    return SCAState(
        t=t, k=k, N=N,
        rows=rows.copy(),
        row_inv=row_inv,
        row_interactions=row_interactions,
        coverage_count=coverage_count,
        uncovered_count=uncovered_count,
        singleton_count=singleton_count,
    )


# ---------------------------------------------------------------------------
# Differential evaluation
# ---------------------------------------------------------------------------

def delta_for_swap(
    state: SCAState, row_id: int, pos_i: int, pos_j: int
) -> SwapDelta:
    """
    Compute the effect of swapping positions pos_i and pos_j in row row_id
    without modifying the state.

    Only subsets containing either swapped symbol can change their covered
    interaction_id.  All other subsets are unaffected.
    """
    row = state.rows[row_id]
    a = int(row[pos_i])   # symbol currently at pos_i
    b = int(row[pos_j])   # symbol currently at pos_j

    if a == b:
        return SwapDelta(changes=[], delta_uncovered=0, delta_singletons=0)

    subsets = all_subsets(state.k, state.t)
    sym_subsets = symbol_to_subset_indices(state.k, state.t)

    # Compute inverse permutation for the new row in O(k) by updating two entries
    new_inv = state.row_inv[row_id].copy()
    new_inv[a] = pos_j
    new_inv[b] = pos_i

    # Union of subset indices containing a or b
    affected: set[int] = set(sym_subsets[a]) | set(sym_subsets[b])

    changes: list[tuple[int, int, int]] = []
    delta_uncovered = 0
    delta_singletons = 0

    for idx in affected:
        subset = subsets[idx]
        old_id = int(state.row_interactions[row_id, idx])
        new_id = compute_interaction_id(subset, new_inv, state.t)

        if old_id == new_id:
            continue

        changes.append((idx, old_id, new_id))

        old_cnt = int(state.coverage_count[old_id])
        new_cnt = int(state.coverage_count[new_id])

        # Effect of uncovering old_id by this row
        if old_cnt == 1:
            delta_uncovered += 1    # was covered only by this row → now uncovered
            delta_singletons -= 1
        elif old_cnt == 2:
            delta_singletons += 1   # neighbour drops from double to singleton

        # Effect of covering new_id by this row
        if new_cnt == 0:
            delta_uncovered -= 1    # was uncovered → now covered
            delta_singletons += 1
        elif new_cnt == 1:
            delta_singletons -= 1   # was singleton → now double

    return SwapDelta(
        changes=changes,
        delta_uncovered=delta_uncovered,
        delta_singletons=delta_singletons,
    )


def apply_swap(
    state: SCAState, row_id: int, pos_i: int, pos_j: int, delta: SwapDelta
) -> None:
    """Apply a swap in-place, using the precomputed delta."""
    row = state.rows[row_id]
    a, b = int(row[pos_i]), int(row[pos_j])

    # Update row and its inverse
    row[pos_i], row[pos_j] = b, a
    state.row_inv[row_id, a] = pos_j
    state.row_inv[row_id, b] = pos_i

    # Update per-row interaction table and global coverage counts
    for subset_idx, old_id, new_id in delta.changes:
        state.row_interactions[row_id, subset_idx] = new_id
        state.coverage_count[old_id] -= 1
        state.coverage_count[new_id] += 1

    state.uncovered_count += delta.delta_uncovered
    state.singleton_count += delta.delta_singletons


def rollback_swap(
    state: SCAState, row_id: int, pos_i: int, pos_j: int, delta: SwapDelta
) -> None:
    """Undo an apply_swap (a swap is its own inverse)."""
    row = state.rows[row_id]
    # After apply: row[pos_i]=b, row[pos_j]=a — swapping again restores original
    b, a = int(row[pos_i]), int(row[pos_j])

    row[pos_i], row[pos_j] = a, b
    state.row_inv[row_id, a] = pos_i
    state.row_inv[row_id, b] = pos_j

    for subset_idx, old_id, new_id in delta.changes:
        state.row_interactions[row_id, subset_idx] = old_id
        state.coverage_count[new_id] -= 1
        state.coverage_count[old_id] += 1

    state.uncovered_count -= delta.delta_uncovered
    state.singleton_count -= delta.delta_singletons


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def copy_state(state: SCAState) -> SCAState:
    return SCAState(
        t=state.t, k=state.k, N=state.N,
        rows=state.rows.copy(),
        row_inv=state.row_inv.copy(),
        row_interactions=state.row_interactions.copy(),
        coverage_count=state.coverage_count.copy(),
        uncovered_count=state.uncovered_count,
        singleton_count=state.singleton_count,
    )


def add_row(state: SCAState, row: np.ndarray) -> SCAState:
    new_rows = np.vstack([state.rows, row.reshape(1, -1)])
    return full_recompute(new_rows, state.t, state.k)


def remove_row(state: SCAState, row_id: int) -> SCAState:
    new_rows = np.delete(state.rows, row_id, axis=0)
    return full_recompute(new_rows, state.t, state.k)


def row_unique_coverage(state: SCAState, row_id: int) -> int:
    """Number of interactions covered exclusively by row row_id."""
    iids = state.row_interactions[row_id]
    return int(np.sum(state.coverage_count[iids] == 1))
