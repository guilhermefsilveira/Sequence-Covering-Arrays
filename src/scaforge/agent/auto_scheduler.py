"""
Auto-scheduler: builds a job queue from a time budget and runs campaigns.

Instead of specifying a single (t, k, N) target, the user gives a total time
budget and a grid of (t, k) pairs.  The scheduler:

  1. Looks up the best known starting N for each pair from data/bounds.csv
     (falls back to a heuristic if no entry exists).
  2. Distributes the budget across jobs according to the chosen strategy.
  3. Runs each job by calling run_campaign(), which performs greedy init +
     simulated annealing + destroy-and-repair.
  4. Calls on_event() after each log line so dashboards can stream progress.

Strategies
----------
breadth  — equal time per (t, k) pair; best for broad exploration.
depth    — full budget on each pair in order; best for drilling into a target.
priority — time proportional to universe size C(k,t)*t!; hard pairs get more.

Usage
-----
    run_auto(budget_minutes=60, t_min=2, t_max=3, k_min=4, k_max=10,
             strategy="breadth", on_event=print)
"""
from __future__ import annotations

import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from math import comb, factorial
from typing import Callable

import numpy as np

# ---------------------------------------------------------------------------
# Job definition
# ---------------------------------------------------------------------------

@dataclass
class AutoJob:
    t: int
    k: int
    start_N: int
    budget_seconds: float
    universe_size: int = field(init=False)

    def __post_init__(self) -> None:
        self.universe_size = comb(self.k, self.t) * factorial(self.t)


@dataclass
class AutoResult:
    t: int
    k: int
    best_N: int
    valid: bool
    record: bool        # True if N < start_N (improved on starting bound)
    runtime_seconds: float
    witness_path: str = ""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fallback_start_N(t: int, k: int) -> int:
    """Rough heuristic upper bound when bounds.csv has no entry for (t, k).

    We know SCAN(t, k) ≥ t! (counting argument), so we start a bit above
    that.  The formula t! * ceil(k/t) is loose but always constructible,
    giving the campaign somewhere to begin.
    """
    t_fact = factorial(t)
    # Grows roughly as t! * ceil(k / t) — loose but always constructible
    return t_fact * max(2, math.ceil(k / t))


def _lookup_bounds(t_min: int, t_max: int, k_min: int, k_max: int) -> dict[tuple[int, int], int]:
    """Return best known start_N for each (t, k) in the grid, skipping exact pairs."""
    try:
        from ..bounds import load_bounds
        all_entries = load_bounds()
        # exact status means UB==LB (solved) — nothing to improve
        exact_pairs = {(e.t, e.k) for e in all_entries if e.status == "exact"}
        entries = {(e.t, e.k): e.best_upper_bound for e in all_entries}
    except Exception:
        exact_pairs: set[tuple[int, int]] = set()
        entries = {}
    result: dict[tuple[int, int], int] = {}
    for t in range(t_min, t_max + 1):
        for k in range(max(t + 1, k_min), k_max + 1):
            if (t, k) in exact_pairs:
                continue
            result[(t, k)] = entries.get((t, k), _fallback_start_N(t, k))
    return result


# ---------------------------------------------------------------------------
# Job builder strategies
# ---------------------------------------------------------------------------

def _build_jobs_breadth(
    t_min: int, t_max: int, k_min: int, k_max: int,
    total_budget_seconds: float,
) -> list[AutoJob]:
    """Equal time per (t,k) pair, ordered easiest-first by universe size.

    Good default: spreads effort broadly and shows results quickly for
    small pairs before moving on to harder ones.
    """
    starts = _lookup_bounds(t_min, t_max, k_min, k_max)
    if not starts:
        return []
    per_job = total_budget_seconds / len(starts)
    jobs = sorted(
        [AutoJob(t, k, n, per_job) for (t, k), n in starts.items()],
        key=lambda j: j.universe_size,
    )
    return jobs


def _build_jobs_depth(
    t_min: int, t_max: int, k_min: int, k_max: int,
    total_budget_seconds: float,
) -> list[AutoJob]:
    """Full budget on each pair, easiest first.

    Use this when you want to really drill into one (t,k) at a time
    rather than spreading time thinly.  The first pair gets the entire
    budget; subsequent pairs only run if the first finishes early.
    """
    starts = _lookup_bounds(t_min, t_max, k_min, k_max)
    if not starts:
        return []
    jobs = sorted(
        [AutoJob(t, k, n, total_budget_seconds) for (t, k), n in starts.items()],
        key=lambda j: j.universe_size,
    )
    return jobs


def _build_jobs_priority(
    t_min: int, t_max: int, k_min: int, k_max: int,
    total_budget_seconds: float,
) -> list[AutoJob]:
    """Time proportional to universe size C(k,t)*t!.

    Harder pairs (more interactions to cover) receive a bigger slice of
    the total budget.  Useful when the easy pairs are already solved and
    you want to focus compute on the genuinely difficult frontiers.
    """
    starts = _lookup_bounds(t_min, t_max, k_min, k_max)
    if not starts:
        return []
    total_size = sum(comb(k, t) * factorial(t) for (t, k) in starts)
    jobs = sorted(
        [
            AutoJob(
                t, k, n,
                total_budget_seconds * (comb(k, t) * factorial(t)) / total_size,
            )
            for (t, k), n in starts.items()
        ],
        key=lambda j: j.universe_size,
    )
    return jobs


STRATEGIES = {
    "breadth": _build_jobs_breadth,
    "depth": _build_jobs_depth,
    "priority": _build_jobs_priority,
}


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_auto(
    budget_minutes: float,
    t_min: int = 2,
    t_max: int = 3,
    k_min: int = 4,
    k_max: int = 10,
    strategy: str = "breadth",
    workers: int = 1,
    base_seed: int = 42,
    on_event: Callable[[str], None] | None = None,
) -> list[AutoResult]:
    """
    Run a time-budgeted sequence of campaigns.

    Parameters
    ----------
    budget_minutes:
        Total wall-clock time to use across all experiments.
    t_min, t_max, k_min, k_max:
        Grid of (t, k) pairs to explore.
    strategy:
        "breadth"  — equal time per pair (default)
        "depth"    — full budget on each pair sequentially
        "priority" — more time for harder pairs
    workers:
        Independent worker processes to use for each campaign task.
    on_event:
        Callback called with a human-readable progress string after
        each significant event (useful for live dashboard updates).
    """
    from ..agent.orchestrator import run_campaign

    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy {strategy!r}. Choose from {list(STRATEGIES)}")

    total_budget_seconds = budget_minutes * 60.0
    jobs = STRATEGIES[strategy](t_min, t_max, k_min, k_max, total_budget_seconds)

    if not jobs:
        if on_event:
            on_event("⚠️  No valid (t, k) pairs in the specified range.")
        return []

    def _emit(msg: str) -> None:
        if on_event:
            on_event(msg)

    _emit(
        f"🚀 Auto mode: {len(jobs)} job(s), "
        f"strategy={strategy}, total budget={budget_minutes:.1f} min"
    )
    for j in jobs:
        _emit(
            f"   • SCA({j.start_N}; {j.t}, {j.k}) "
            f"— {j.budget_seconds/60:.1f} min  "
            f"(universe={j.universe_size})"
        )

    wall_start = time.perf_counter()
    results: list[AutoResult] = []
    rng = np.random.default_rng(base_seed)
    executor = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None

    for idx, job in enumerate(jobs):
        elapsed = time.perf_counter() - wall_start
        remaining = total_budget_seconds - elapsed
        if remaining <= 0:
            _emit("⏱️  Total budget exhausted — stopping.")
            break

        effective_budget = min(job.budget_seconds, remaining)
        _emit(
            f"\n[{idx+1}/{len(jobs)}] t={job.t} k={job.k} "
            f"start_N={job.start_N} budget={effective_budget/60:.1f} min"
        )

        job_start = time.perf_counter()
        seed = int(rng.integers(2**31))
        best_N = job.start_N
        record = False

        run_campaign(
            t=job.t,
            k=job.k,
            start_N=job.start_N,
            budget_per_N=effective_budget,
            workers=workers,
            base_seed=seed,
            verbose=False,
            _on_event=lambda msg: _emit(f"    {msg}"),
            _on_record=lambda new_N: setattr(job, "_best_N", new_N),
            _executor=executor,
        )

        # Derive validity and best N from the leaderboard (ground truth)
        valid = False
        try:
            from ..agent.leaderboard import load_leaderboard
            lb_entries = [
                e for e in load_leaderboard()
                if e.t == job.t and e.k == job.k and e.verified
            ]
            if lb_entries:
                best_N = min(e.N for e in lb_entries)
                record = best_N < job.start_N
                valid = True
        except Exception:
            pass

        runtime = time.perf_counter() - job_start
        status = (
            "🔎 Potential improvement"
            if record
            else ("✅ Valid construction" if valid else "⚠️ no verified result")
        )
        _emit(
            f"    → best N={best_N} ({status}, {runtime/60:.1f} min)"
        )
        results.append(AutoResult(
            t=job.t, k=job.k,
            best_N=best_N, valid=valid, record=record,
            runtime_seconds=runtime,
        ))

    if executor is not None:
        executor.shutdown()

    total_time = time.perf_counter() - wall_start
    records = sum(1 for r in results if r.record)
    _emit(
        f"\n✅ Auto session complete: {len(results)} job(s) run, "
        f"{records} new record(s), {total_time/60:.1f} min total."
    )
    return results
