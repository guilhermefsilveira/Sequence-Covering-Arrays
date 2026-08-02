"""
SCAForge: AI-Guided Search for Sequence Covering Array Bounds.

interaction_id = subset_id * factorial(t) + pattern_id

  subset_id  — combinatorial number system index of sorted t-subset of [k]
  pattern_id — Lehmer rank of the relative ordering of subset elements
"""
from math import comb, factorial
from itertools import combinations, permutations as _iterperms
from functools import lru_cache
import numpy as np


# ---------------------------------------------------------------------------
# Cached combinatorial building blocks
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def all_subsets(k: int, t: int) -> tuple[tuple[int, ...], ...]:
    """All sorted t-subsets of [k], in combinatorial-number-system order."""
    return tuple(combinations(range(k), t))


@lru_cache(maxsize=None)
def all_pattern_perms(t: int) -> tuple[tuple[int, ...], ...]:
    """All permutations of [0..t-1] in lexicographic order."""
    return tuple(_iterperms(range(t)))


@lru_cache(maxsize=None)
def universe_size(k: int, t: int) -> int:
    """Total number of required interactions: C(k,t) * t!"""
    return comb(k, t) * factorial(t)


# ---------------------------------------------------------------------------
# Indexing functions
# ---------------------------------------------------------------------------

def subset_id(subset: tuple[int, ...]) -> int:
    """
    Combinatorial number system: maps sorted tuple to index in [0, C(k, t)).

    For sorted (c_0 < c_1 < ... < c_{t-1}):
        id = sum_{i=0}^{t-1}  C(c_i, i+1)
    """
    return sum(comb(s, i + 1) for i, s in enumerate(subset))


def lehmer_rank(perm: tuple[int, ...]) -> int:
    """Factorial number system rank of a permutation of [0..t-1]."""
    t = len(perm)
    rank = 0
    available = list(range(t))
    for i in range(t):
        pos = available.index(perm[i])
        rank += pos * factorial(t - 1 - i)
        available.pop(pos)
    return rank


def compute_interaction_id(subset: tuple[int, ...], row_inv: np.ndarray, t: int) -> int:
    """
    Interaction ID covered by a row (given its inverse permutation) for one subset.

    row_inv[sym] = position of sym in the row.
    """
    ft = factorial(t)
    # Sort subset elements by their position in the row → covered pattern
    pattern = tuple(sorted(subset, key=lambda s: int(row_inv[s])))
    sid = subset_id(subset)
    rank_map = {s: i for i, s in enumerate(subset)}
    perm_of_ranks = tuple(rank_map[p] for p in pattern)
    pid = lehmer_rank(perm_of_ranks)
    return sid * ft + pid


def row_covered_interactions(row: np.ndarray, k: int, t: int) -> np.ndarray:
    """
    For every t-subset of [k], return the interaction_id covered by this row.
    Returns int64 array of length C(k, t), indexed by subset index.
    """
    subsets = all_subsets(k, t)
    inv = np.argsort(row)          # inv[sym] = position of sym in row
    result = np.empty(len(subsets), dtype=np.int64)
    for idx, subset in enumerate(subsets):
        result[idx] = compute_interaction_id(subset, inv, t)
    return result


@lru_cache(maxsize=None)
def symbol_to_subset_indices(k: int, t: int) -> tuple[tuple[int, ...], ...]:
    """
    For each symbol in [k], precompute the tuple of subset indices
    (into all_subsets(k, t)) that contain that symbol.
    Used for fast delta computation: only iterate over affected subsets.
    """
    subsets = all_subsets(k, t)
    buckets: list[list[int]] = [[] for _ in range(k)]
    for idx, subset in enumerate(subsets):
        for s in subset:
            buckets[s].append(idx)
    return tuple(tuple(lst) for lst in buckets)


def interaction_id_to_components(iid: int, t: int) -> tuple[int, int]:
    """Decompose an interaction_id into (subset_id, pattern_id)."""
    ft = factorial(t)
    return iid // ft, iid % ft
