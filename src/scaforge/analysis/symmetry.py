"""
Symmetry utilities for SCA constructions.

A global symbol relabelling (bijection [k] → [k]) preserves SCA validity.
These functions normalise witnesses for duplicate detection and can optionally
reduce the search space.

All symmetry rules used in search must have a written proof in
docs/mathematics.md before being activated.
"""
from __future__ import annotations
import numpy as np
from ..model import SCAState
from ..coverage import full_recompute


def relabel_symbols(rows: np.ndarray, mapping: np.ndarray) -> np.ndarray:
    """
    Apply a global symbol relabelling: new_rows[r, pos] = mapping[rows[r, pos]].
    `mapping` must be a permutation of [0..k-1].
    """
    return mapping[rows]


def canonicalize_first_row(rows: np.ndarray) -> np.ndarray:
    """
    Apply the unique global relabelling that maps row 0 to 0 1 2 ... k-1.

    This is WLOG because a global symbol permutation does not change coverage.
    Any SCA search can fix the first row to the identity permutation.
    Documented in docs/mathematics.md §Symmetry.
    """
    k = rows.shape[1]
    first = rows[0]
    # Build inverse: mapping[first[pos]] = pos
    mapping = np.empty(k, dtype=np.int64)
    for pos, sym in enumerate(first):
        mapping[int(sym)] = pos
    return relabel_symbols(rows, mapping)


def identity_first_row(t: int, k: int) -> np.ndarray:
    """Return the identity permutation [0, 1, ..., k-1] as the fixed first row."""
    return np.arange(k, dtype=np.int64)
