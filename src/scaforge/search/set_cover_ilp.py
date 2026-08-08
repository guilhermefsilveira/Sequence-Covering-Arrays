"""
Global set-cover ILP for SCA construction.

Directly solves:
  min  ∑_p x_p
  s.t. ∑_{p covers s} x_p ≥ 1   for every ordered t-interaction s
       x_p ∈ {0,1}               for every p ∈ S_k
       ∑_p x_p ≤ upper_bound_N   (optional row-count ceiling)

For (t=4, k=8) this is 40 320 Boolean variables and 1 680 constraints —
a tractable ILP for modern CP-SAT / pseudo-Boolean solvers.

Additionally supports "warm-start from witness": fix x_p = 1 for all rows
already in a known valid SCA, then let CP-SAT try to tighten the bound.

Requires OR-Tools (ortools) for the CP-SAT backend.
Provides a greedy lower-quality fallback when OR-Tools is absent.
"""
from __future__ import annotations
import itertools
import time
from math import comb, factorial

import numpy as np

from ..model import SCAState
from ..coverage import full_recompute
from ..interaction_index import universe_size, row_covered_interactions

_ORTOOLS_AVAILABLE = False
try:
    from ortools.sat.python import cp_model as _cp_model  # type: ignore
    _ORTOOLS_AVAILABLE = True
except ImportError:
    pass


# ---------------------------------------------------------------------------
# Coverage matrix
# ---------------------------------------------------------------------------

def _build_full_coverage(
    t: int, k: int
) -> tuple[list[tuple[int, ...]], np.ndarray]:
    """
    Enumerate all k! permutations and build a Boolean coverage matrix.

    Returns
    -------
    all_perms   : list of k! permutations (tuples)
    cover_mat   : uint8 array of shape (k!, universe_size), 1 iff perm covers interaction
    """
    all_perms = list(itertools.permutations(range(k)))
    U = universe_size(k, t)
    cover_mat = np.zeros((len(all_perms), U), dtype=np.uint8)
    row_arr = np.empty(k, dtype=np.int64)
    for i, perm in enumerate(all_perms):
        row_arr[:] = perm
        iids = row_covered_interactions(row_arr, k, t)
        cover_mat[i, iids] = 1
    return all_perms, cover_mat


# ---------------------------------------------------------------------------
# Greedy fallback
# ---------------------------------------------------------------------------

def _greedy_set_cover(
    all_perms: list[tuple[int, ...]],
    cover_mat: np.ndarray,
    upper_bound_N: int,
) -> list[tuple[int, ...]] | None:
    """
    Greedy set cover: at each step pick the permutation covering the most
    currently uncovered interactions.  Not optimal but very fast.
    """
    U = cover_mat.shape[1]
    covered = np.zeros(U, dtype=bool)
    chosen: list[tuple[int, ...]] = []

    while not covered.all() and len(chosen) < upper_bound_N:
        scores = cover_mat[:, ~covered].sum(axis=1)
        best = int(np.argmax(scores))
        if scores[best] == 0:
            break
        covered |= cover_mat[best].astype(bool)
        chosen.append(all_perms[best])
        # Zero out the chosen row so it won't be picked again
        cover_mat[best] = 0

    return chosen if covered.all() else None


# ---------------------------------------------------------------------------
# CP-SAT solver
# ---------------------------------------------------------------------------

def _solve_set_cover_cpsat(
    all_perms: list[tuple[int, ...]],
    cover_mat: np.ndarray,
    upper_bound_N: int,
    budget_seconds: float,
    warm_start_rows: list[tuple[int, ...]] | None = None,
) -> list[tuple[int, ...]] | None:
    """
    Solve the minimum set-cover ILP via OR-Tools CP-SAT.

    warm_start_rows : optional list of permutations forming a known valid SCA.
        CP-SAT will use this as an initial hint and try to improve upon it.
    """
    n_perms, U = cover_mat.shape
    perm_index = {p: i for i, p in enumerate(all_perms)}

    model = _cp_model.CpModel()
    x = [model.NewBoolVar(f"x{i}") for i in range(n_perms)]

    # Coverage constraints — built column-wise for efficiency
    for s in range(U):
        covering_perms = list(np.where(cover_mat[:, s])[0])
        if not covering_perms:
            return None  # universe element s is uncoverable (impossible)
        model.AddBoolOr([x[i] for i in covering_perms])

    # Row-count ceiling
    model.Add(sum(x) <= upper_bound_N)

    # Objective: minimise total rows
    model.Minimize(sum(x))

    # Warm start hint from known solution
    if warm_start_rows:
        for perm in warm_start_rows:
            idx = perm_index.get(perm)
            if idx is not None:
                model.AddHint(x[idx], 1)

    # Fix identity row (removes one degree of relabelling symmetry)
    identity = tuple(range(len(all_perms[0])))
    id_idx = perm_index.get(identity)
    if id_idx is not None:
        model.Add(x[id_idx] == 1)

    solver = _cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = budget_seconds
    solver.parameters.log_search_progress = False
    status = solver.Solve(model)

    if status in (_cp_model.OPTIMAL, _cp_model.FEASIBLE):
        return [all_perms[i] for i in range(n_perms) if solver.Value(x[i])]
    return None


# ---------------------------------------------------------------------------
# Main function
# ---------------------------------------------------------------------------

def set_cover_ilp(
    t: int,
    k: int,
    upper_bound_N: int,
    budget_seconds: float,
    warm_start_state: SCAState | None = None,
    verbose: bool = False,
) -> SCAState | None:
    """
    Directly solve the minimum set-cover ILP for SCA(N; t, k) with N ≤ upper_bound_N.

    Parameters
    ----------
    t, k            : SCA strength and alphabet size.
    upper_bound_N   : ceiling on the number of rows; also used as warm-start hint.
    budget_seconds  : wall-clock time limit for the ILP solver.
    warm_start_state: optional existing valid SCA(N*; t, k) to seed the solver.
    verbose         : print progress messages.

    Returns a valid SCAState if found, else None.
    """
    if not _ORTOOLS_AVAILABLE:
        if verbose:
            print("[set_cover_ilp] OR-Tools not available; using greedy fallback")
        all_perms, cover_mat = _build_full_coverage(t, k)
        rows = _greedy_set_cover(all_perms, cover_mat, upper_bound_N)
        if rows is None:
            return None
        return full_recompute(np.array(rows, dtype=np.int64), t, k)

    start = time.perf_counter()

    if verbose:
        U = universe_size(k, t)
        from math import factorial as _fact
        n_perms = _fact(k)
        print(f"[set_cover_ilp] Building coverage matrix: {n_perms} perms × {U} interactions")

    all_perms, cover_mat = _build_full_coverage(t, k)

    if verbose:
        elapsed = time.perf_counter() - start
        print(f"[set_cover_ilp] Coverage matrix built in {elapsed:.1f}s")

    warm_rows: list[tuple[int, ...]] | None = None
    if warm_start_state is not None and warm_start_state.uncovered_count == 0:
        warm_rows = [tuple(int(x) for x in row) for row in warm_start_state.rows]

    remaining = budget_seconds - (time.perf_counter() - start)
    rows = _solve_set_cover_cpsat(
        all_perms, cover_mat, upper_bound_N, remaining, warm_rows
    )

    if rows is None:
        if verbose:
            print("[set_cover_ilp] No solution found within budget")
        return None

    state = full_recompute(np.array(rows, dtype=np.int64), t, k)

    if verbose:
        status = "VALID" if state.uncovered_count == 0 else f"INVALID ({state.uncovered_count} missing)"
        print(f"[set_cover_ilp] Result: SCA({state.N}; {t}, {k}) — {status}")

    return state if state.uncovered_count == 0 else None
