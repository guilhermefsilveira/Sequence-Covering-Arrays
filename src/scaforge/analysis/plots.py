"""
Plotting utilities for SCA analysis.

Requires matplotlib (optional dependency).
"""
from __future__ import annotations

_MATPLOTLIB_AVAILABLE = False
try:
    import matplotlib.pyplot as plt
    import matplotlib
    _MATPLOTLIB_AVAILABLE = True
except ImportError:
    pass

from ..model import SCAState
from .structure import coverage_histogram, unique_coverage_per_row, kendall_tau_matrix


def plot_coverage_histogram(state: SCAState, ax=None):
    """Bar chart of coverage multiplicity distribution."""
    if not _MATPLOTLIB_AVAILABLE:
        raise ImportError("matplotlib is required for plotting")
    hist = coverage_histogram(state)
    if ax is None:
        _, ax = plt.subplots()
    ax.bar(list(hist.keys()), list(hist.values()))
    ax.set_xlabel("Coverage count")
    ax.set_ylabel("Number of interactions")
    ax.set_title(f"Coverage histogram SCA(?; {state.t}, {state.k}), N={state.N}")
    return ax


def plot_unique_coverage(state: SCAState, ax=None):
    """Bar chart of unique-coverage per row."""
    if not _MATPLOTLIB_AVAILABLE:
        raise ImportError("matplotlib is required for plotting")
    uc = unique_coverage_per_row(state)
    if ax is None:
        _, ax = plt.subplots()
    ax.bar(range(state.N), uc)
    ax.set_xlabel("Row index")
    ax.set_ylabel("Unique interactions covered")
    ax.set_title(f"Unique coverage per row, N={state.N}")
    return ax


def plot_kendall_tau(state: SCAState, ax=None):
    """Heatmap of pairwise Kendall tau distances."""
    if not _MATPLOTLIB_AVAILABLE:
        raise ImportError("matplotlib is required for plotting")
    D = kendall_tau_matrix(state)
    if ax is None:
        _, ax = plt.subplots()
    im = ax.imshow(D, vmin=0, vmax=1, cmap="viridis")
    plt.colorbar(im, ax=ax)
    ax.set_title(f"Kendall tau distances, N={state.N}")
    return ax
