"""
Structural analysis of SCA constructions.

Computes properties useful for understanding why constructions are good:
- pairwise Kendall tau distances
- coverage multiplicity histogram
- row unique-coverage contributions
- symbol position distributions
"""
from __future__ import annotations
import numpy as np
from ..model import SCAState
from ..coverage import row_unique_coverage


def kendall_tau_matrix(state: SCAState) -> np.ndarray:
    """
    N×N matrix of normalised Kendall tau distances between rows.
    Distance is in [0, 1] (0 = identical, 1 = reverse).
    """
    N, k = state.N, state.k
    max_pairs = k * (k - 1) / 2
    dist = np.zeros((N, N))
    for i in range(N):
        for j in range(i + 1, N):
            inv_i = state.row_inv[i]
            # Count discordant pairs
            discordant = 0
            ri = state.rows[i]
            rj = state.rows[j]
            inv_j = state.row_inv[j]
            for a in range(k):
                for b in range(a + 1, k):
                    if (inv_i[a] < inv_i[b]) != (inv_j[a] < inv_j[b]):
                        discordant += 1
            d = discordant / max_pairs
            dist[i, j] = d
            dist[j, i] = d
    return dist


def coverage_histogram(state: SCAState) -> dict[int, int]:
    """
    Histogram of coverage counts.
    Returns {coverage_count: number_of_interactions}.
    """
    counts = state.coverage_count
    hist: dict[int, int] = {}
    for v in counts:
        hist[int(v)] = hist.get(int(v), 0) + 1
    return dict(sorted(hist.items()))


def unique_coverage_per_row(state: SCAState) -> np.ndarray:
    """Array of unique-coverage counts per row."""
    return np.array(
        [row_unique_coverage(state, r) for r in range(state.N)], dtype=np.int64
    )


def symbol_position_distribution(state: SCAState) -> np.ndarray:
    """
    k×k matrix where [sym, pos] = fraction of rows placing sym at position pos.
    A uniform distribution (1/k everywhere) indicates no positional bias.
    """
    k = state.k
    freq = np.zeros((k, k), dtype=float)
    for r in range(state.N):
        for pos, sym in enumerate(state.rows[r]):
            freq[int(sym), pos] += 1.0
    freq /= state.N
    return freq


def summary(state: SCAState) -> dict:
    """Return a structured summary dict for logging or display."""
    hist = coverage_histogram(state)
    uc = unique_coverage_per_row(state)
    return {
        "t": state.t,
        "k": state.k,
        "N": state.N,
        "uncovered_count": state.uncovered_count,
        "singleton_count": state.singleton_count,
        "coverage_histogram": hist,
        "unique_coverage_per_row": uc.tolist(),
        "min_unique": int(uc.min()) if len(uc) > 0 else 0,
        "max_unique": int(uc.max()) if len(uc) > 0 else 0,
    }
