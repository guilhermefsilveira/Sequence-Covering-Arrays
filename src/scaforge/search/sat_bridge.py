"""
SAT bridge (stub).

For small instances or final repair phases, encode SCA feasibility as a
SAT problem via PySAT.  This module is a secondary tool; PySAT is an
optional dependency and is not required for the core solver.
"""
from __future__ import annotations
from ..model import SCAState

_PYSAT_AVAILABLE = False
try:
    from pysat.solvers import Glucose3  # type: ignore
    _PYSAT_AVAILABLE = True
except ImportError:
    pass


def sat_available() -> bool:
    return _PYSAT_AVAILABLE


def sat_verify_feasibility(t: int, k: int, N: int) -> bool | None:
    """
    Return True if an SCA(N; t, k) is feasible according to SAT,
    False if proven infeasible, None if SAT solver not available or timed out.

    This is a stub — the full encoding is left for a future implementation
    milestone (Milestone 7: SAT bridge).
    """
    if not _PYSAT_AVAILABLE:
        return None
    raise NotImplementedError(
        "Full SAT encoding not yet implemented. "
        "Use heuristic search for feasibility testing."
    )
