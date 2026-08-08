"""
Campaign orchestrator: runs a sequence of N-reduction attempts.

For each N starting from start_N:
  1. Construct an initial SCA(N; t, k) using greedy + SA.
  2. Verify it.
  3. Attempt destroy-and-repair to find SCA(N-1; t, k).
  4. If found, continue with N-1; otherwise stop.
"""
from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np

from ..bounds import update_bound
from ..model import SCAState
from ..search.destroy_repair import destroy_repair
from ..search.greedy import greedy_construct
from ..search.simulated_annealing import simulated_annealing
from ..verifier_fast import verify_sca_fast
from ..verifier_reference import verify_sca as ref_verify
from ..witness import make_witness
from .experiment_schema import ExperimentResult
from .leaderboard import LeaderboardEntry, update_leaderboard

_RESULTS_FILE = (
    Path(__file__).parent.parent.parent.parent / "experiments" / "results.jsonl"
)
_WITNESSES_DIR = (
    Path(__file__).parent.parent.parent.parent / "witnesses"
)


def _construct_attempt(args: tuple[int, int, int, float, int]) -> tuple[int, SCAState]:
    t, k, N, budget_seconds, seed = args
    init = greedy_construct(t, k, N, np.random.default_rng(seed))
    if init.uncovered_count > 0:
        init = simulated_annealing(init, budget_seconds=budget_seconds, seed=seed)
    return seed, init


def _repair_attempt(args: tuple[SCAState, float, int]) -> tuple[int, SCAState]:
    state, budget_seconds, seed = args
    return seed, destroy_repair(state, budget_seconds=budget_seconds, seed=seed)


def _best_attempt(
    worker_fn: Callable[[tuple], tuple[int, SCAState]],
    attempts: list[tuple],
    workers: int,
    executor: ProcessPoolExecutor | None = None,
) -> tuple[int, SCAState]:
    if workers == 1:
        return worker_fn(attempts[0])

    if executor is None:
        with ProcessPoolExecutor(max_workers=workers) as temporary_executor:
            results = list(temporary_executor.map(worker_fn, attempts))
    else:
        results = list(executor.map(worker_fn, attempts))
    return min(results, key=lambda item: (
        item[1].uncovered_count,
        item[1].singleton_count,
    ))


def _log_result(result: ExperimentResult) -> None:
    _RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(_RESULTS_FILE, "a", encoding="utf-8") as f:
        f.write(result.model_dump_json() + "\n")


def run_campaign(
    t: int,
    k: int,
    start_N: int,
    budget_per_N: float = 300.0,
    workers: int = 1,
    base_seed: int = 42,
    verbose: bool = True,
    _on_event: Callable[[str], None] | None = None,
    _on_record: Callable[[int], None] | None = None,
    _executor: ProcessPoolExecutor | None = None,
) -> None:
    if workers < 1:
        raise ValueError("workers must be at least 1")

    rng = np.random.default_rng(base_seed)
    N = start_N
    owns_executor = workers > 1 and _executor is None
    executor = _executor
    if owns_executor:
        executor = ProcessPoolExecutor(max_workers=workers)

    def _log(msg: str) -> None:
        if verbose:
            print(f"[campaign] {msg}")
        if _on_event:
            _on_event(msg)

    _log(f"Starting campaign t={t} k={k} starting N={N} workers={workers}")

    while True:
        t0 = time.perf_counter()
        construction_seeds = [int(rng.integers(2**31)) for _ in range(workers)]

        # Phase 1: Build initial valid SCA(N; t, k)
        _log(f"N={N}: running {workers} construction attempt(s)...")
        seed, init = _best_attempt(
            _construct_attempt,
            [
                (t, k, N, budget_per_N * 0.4, attempt_seed)
                for attempt_seed in construction_seeds
            ],
            workers,
            executor,
        )

        if init.uncovered_count != 0:
            _log(f"N={N}: could not build valid SCA, stopping campaign.")
            break

        _log(f"N={N}: valid SCA found in {time.perf_counter()-t0:.1f}s")

        # Phase 2: Fast + reference verification
        fast_result = verify_sca_fast(init.rows.tolist(), t, k)
        ref_result = ref_verify(init.rows.tolist(), t, k)
        assert fast_result.is_valid and ref_result.is_valid, (
            "Verifier mismatch after construction!"
        )

        # Save witness
        witness = make_witness(
            init.rows, t, k, seed=seed,
            notes=f"campaign valid construction N={N}",
        )
        witness_dir = _WITNESSES_DIR / "verified"
        witness_dir.mkdir(parents=True, exist_ok=True)
        witness_path = witness_dir / f"SCA_{N}_{t}_{k}_{seed}.json"
        witness.save(str(witness_path))

        result = ExperimentResult(
            t=t, k=k, N=N, algorithm="greedy+sa", seed=seed,
            budget_seconds=budget_per_N,
            runtime_seconds=time.perf_counter() - t0,
            best_uncovered=0, best_singletons=init.singleton_count,
            verified=True, witness_path=str(witness_path),
            witness_sha256=witness.canonical_hash(),
        )
        _log_result(result)
        update_leaderboard(LeaderboardEntry(
            t=t, k=k, N=N, best_uncovered=0,
            best_singletons=init.singleton_count,
            algorithm="greedy+sa", seed=seed,
            run_id=result.run_id, verified=True,
            witness_path=str(witness_path),
            timestamp_utc=result.timestamp_utc,
        ))

        # Phase 3: Attempt N-1
        _log(
            f"N={N}: running {workers} destroy-and-repair attempt(s) "
            f"for N={N-1}..."
        )
        t1 = time.perf_counter()
        repair_seeds = [int(rng.integers(2**31)) for _ in range(workers)]
        _, dr_result = _best_attempt(
            _repair_attempt,
            [
                (init, budget_per_N * 0.6, attempt_seed)
                for attempt_seed in repair_seeds
            ],
            workers,
            executor,
        )

        dr_time = time.perf_counter() - t1

        if dr_result.uncovered_count == 0:
            _log(
                f"N={N-1}: VALID SCA found! "
                f"(destroy+repair, {dr_time:.1f}s) — candidate_record"
            )
            # Verify
            fast_dr = verify_sca_fast(dr_result.rows.tolist(), t, k)
            ref_dr = ref_verify(dr_result.rows.tolist(), t, k)
            assert fast_dr.is_valid and ref_dr.is_valid

            w2 = make_witness(
                dr_result.rows, t, k, seed=seed,
                notes=f"candidate_record N={N-1}",
            )
            cand_dir = _WITNESSES_DIR / "candidate_records"
            cand_dir.mkdir(parents=True, exist_ok=True)
            cand_path = cand_dir / f"SCA_{N-1}_{t}_{k}_{seed}.json"
            w2.save(str(cand_path))
            update_bound(t, k, N - 1, status="↓ New internal best",
                         notes=f"SCAForge destroy_repair {datetime.now(timezone.utc).date()}")
            if _on_record:
                _on_record(N - 1)
            _log(f"Witness saved: {cand_path}")
            _log(f"SHA-256: {w2.canonical_hash()}")
            N -= 1
        else:
            _log(
                f"N={N-1}: could not improve "
                f"(best_uncovered={dr_result.uncovered_count}). "
                "Stopping campaign."
            )
            break

    if owns_executor and executor is not None:
        executor.shutdown()
