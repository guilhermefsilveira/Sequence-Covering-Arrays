"""
Fast verifier using compact interaction indices.

Must agree exactly with verifier_reference.verify_sca on every input.
Used during search and large benchmarks.
"""
from typing import Sequence
import numpy as np

from .model import VerificationResult
from .interaction_index import (
    row_covered_interactions,
    universe_size,
    all_subsets,
    subset_id,
    lehmer_rank,
)
from math import factorial, comb


def verify_sca_fast(
    rows: Sequence[Sequence[int]], t: int, k: int
) -> VerificationResult:
    """
    Verify via interaction-index coverage counts.
    Returns VerificationResult with missing_count but without the full missing list.
    """
    rows_arr = np.asarray(rows, dtype=np.int64)
    N = len(rows_arr)
    U = universe_size(k, t)

    coverage = np.zeros(U, dtype=np.int32)
    for r in range(N):
        iids = row_covered_interactions(rows_arr[r], k, t)
        np.add.at(coverage, iids, 1)

    missing_ids = np.where(coverage == 0)[0]
    missing_count = len(missing_ids)

    return VerificationResult(
        is_valid=missing_count == 0,
        t=t, k=k, N=N,
        missing_count=missing_count,
    )


def verify_sca_fast_full(
    rows: Sequence[Sequence[int]], t: int, k: int
) -> VerificationResult:
    """
    Like verify_sca_fast but also decodes missing interaction IDs back to
    ordered tuples for compatibility with the reference verifier output.
    """
    rows_arr = np.asarray(rows, dtype=np.int64)
    N = len(rows_arr)
    U = universe_size(k, t)
    ft = factorial(t)

    coverage = np.zeros(U, dtype=np.int32)
    for r in range(N):
        iids = row_covered_interactions(rows_arr[r], k, t)
        np.add.at(coverage, iids, 1)

    missing_ids = np.where(coverage == 0)[0].tolist()

    subsets = all_subsets(k, t)
    # Build CNS-id → subset mapping (lex index != CNS subset_id in general)
    id_to_subset = {subset_id(s): s for s in subsets}
    # Precompute all t! permutations of [0..t-1] in Lehmer order
    from itertools import permutations as _iterperms
    patterns_by_rank = list(_iterperms(range(t)))  # index == lehmer rank

    missing: list[tuple[int, ...]] = []
    for iid in missing_ids:
        sid = iid // ft
        pid = iid % ft
        subset = id_to_subset[sid]   # look up by CNS id, not lex index
        perm_of_ranks = patterns_by_rank[pid]
        # Convert ranks back to actual symbols
        pattern = tuple(subset[r] for r in perm_of_ranks)
        missing.append(pattern)

    return VerificationResult(
        is_valid=len(missing) == 0,
        t=t, k=k, N=N,
        missing_count=len(missing),
        missing=missing,
    )
