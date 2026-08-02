"""Core data structures for SCAForge."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any
import numpy as np


@dataclass
class SwapDelta:
    """
    Precomputed effect of swapping two positions in one row.

    changes: list of (subset_idx, old_interaction_id, new_interaction_id)
             only includes entries where old_id != new_id.
    """
    changes: list[tuple[int, int, int]]
    delta_uncovered: int   # positive = more uncovered (worse)
    delta_singletons: int  # positive = more singletons (worse)


@dataclass
class SCAState:
    """
    Complete state of an N × k SCA search instance for fixed (t, k).

    rows:             (N, k) int64 — current permutation rows
    row_inv:          (N, k) int64 — row_inv[r, sym] = position of sym in row r
    row_interactions: (N, num_subsets) int64 — interaction_id covered per row per subset
    coverage_count:   (universe_size,) int32 — how many rows cover each interaction
    uncovered_count:  number of interactions with coverage_count == 0
    singleton_count:  number of interactions with coverage_count == 1
    """
    t: int
    k: int
    N: int
    rows: np.ndarray
    row_inv: np.ndarray
    row_interactions: np.ndarray
    coverage_count: np.ndarray
    uncovered_count: int
    singleton_count: int

    def score(self) -> tuple[int, int]:
        """(uncovered_count, singleton_count) — lower is better."""
        return (self.uncovered_count, self.singleton_count)

    def is_valid(self) -> bool:
        return self.uncovered_count == 0


@dataclass
class VerificationResult:
    is_valid: bool
    t: int
    k: int
    N: int
    missing_count: int = 0
    missing: list[tuple[int, ...]] = field(default_factory=list)

    def __str__(self) -> str:
        if self.is_valid:
            return f"VALID SCA({self.N}; {self.t}, {self.k})"
        return (
            f"INVALID: {self.missing_count} missing interactions "
            f"for SCA(?; {self.t}, {self.k}) with {self.N} rows"
        )


@dataclass
class SearchConfig:
    t: int
    k: int
    N: int
    algorithm: str = "anneal"
    budget_seconds: float = 60.0
    seed: int = 42
    T_init: float = 1.0
    cooling_rate: float = 0.9999
    num_greedy_candidates: int = 50
    workers: int = 1
    extra: dict[str, Any] = field(default_factory=dict)
