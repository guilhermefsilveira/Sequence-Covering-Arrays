"""
Reference verifier for Sequence Covering Arrays.

IMMUTABLE during autonomous experiments.  This is the mathematical ground
truth.  It is intentionally simple and easy to inspect.

A row covers an ordered t-tuple (s_1, ..., s_t) iff the symbols appear in
that relative left-to-right order in the row.
"""
from itertools import combinations, permutations as _iterperms
from typing import Sequence
import numpy as np

from .model import VerificationResult


def covers(permutation: Sequence[int], ordered_tuple: tuple[int, ...]) -> bool:
    """
    Return True iff ordered_tuple is covered by permutation.

    ordered_tuple is covered iff the position of each symbol in permutation
    is strictly increasing from left to right in ordered_tuple.
    """
    pos = {int(sym): i for i, sym in enumerate(permutation)}
    return all(
        pos[ordered_tuple[i]] < pos[ordered_tuple[i + 1]]
        for i in range(len(ordered_tuple) - 1)
    )


def verify_sca(
    rows: Sequence[Sequence[int]], t: int, k: int
) -> VerificationResult:
    """
    Exhaustively check every ordered t-tuple of distinct symbols from [k].

    Returns a VerificationResult with the full list of uncovered interactions.
    This function is deliberately slow; it is not used during search.
    """
    row_list = [list(r) for r in rows]
    N = len(row_list)
    missing: list[tuple[int, ...]] = []

    for subset in combinations(range(k), t):
        for pattern in _iterperms(subset):
            if not any(covers(row, pattern) for row in row_list):
                missing.append(pattern)

    return VerificationResult(
        is_valid=len(missing) == 0,
        t=t, k=k, N=N,
        missing_count=len(missing),
        missing=missing,
    )
