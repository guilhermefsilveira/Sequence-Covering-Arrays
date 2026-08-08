"""
SCAForge command-line interface.

Usage:
  scaforge verify witness.json [--reference]
  scaforge construct --t 3 --k 20 --N 12 --algorithm greedy
  scaforge search --config configs/frontier/t3_k20.yaml
  scaforge campaign --t 3 --k 20 --start-N 12 --workers 4
  scaforge benchmark configs/benchmark/core.yaml
  scaforge leaderboard
  scaforge bounds show --t 3
  scaforge witness canonicalize witness.json
  scaforge analyze witness.json
"""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path

import click
import numpy as np

try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    _RICH = True
except ImportError:
    _RICH = False

_console = Console() if _RICH else None


def _print(msg: str) -> None:
    if _RICH:
        _console.print(msg)
    else:
        print(msg)


@click.group()
@click.version_option("0.1.0", prog_name="scaforge")
def cli() -> None:
    """SCAForge: AI-Guided Search for Sequence Covering Array Bounds."""


# ---------------------------------------------------------------------------
# scaforge verify
# ---------------------------------------------------------------------------

@cli.command()
@click.argument("witness_file", type=click.Path(exists=True))
@click.option(
    "--reference", is_flag=True,
    help="Use the simple reference verifier (slower, authoritative)."
)
def verify(witness_file: str, reference: bool) -> None:
    """Verify a witness file."""
    from .witness import Witness
    from .verifier_reference import verify_sca as ref_verify
    from .verifier_fast import verify_sca_fast

    try:
        w = Witness.from_file(witness_file)
    except (ValueError, FileNotFoundError) as exc:
        _print(f"[red]Error loading witness: {exc}[/red]" if _RICH else f"Error: {exc}")
        sys.exit(1)

    if reference:
        result = ref_verify(w.rows, w.t, w.k)
    else:
        from .verifier_fast import verify_sca_fast_full
        result = verify_sca_fast_full(w.rows, w.t, w.k)

    status = "[green]VALID[/green]" if (_RICH and result.is_valid) else (
        "VALID" if result.is_valid else "INVALID"
    )
    if _RICH and not result.is_valid:
        status = "[red]INVALID[/red]"

    _print(f"Result: {status}")
    _print(f"  SCA({w.N}; {w.t}, {w.k})")
    _print(f"  Missing interactions: {result.missing_count}")
    if result.is_valid:
        _print(f"  SHA-256: {w.canonical_hash()}")

    sys.exit(0 if result.is_valid else 1)


# ---------------------------------------------------------------------------
# scaforge construct
# ---------------------------------------------------------------------------

@cli.command()
@click.option("--t", "t_val", required=True, type=int, help="Strength parameter t")
@click.option("--k", "k_val", required=True, type=int, help="Number of symbols k")
@click.option("--N", "n_val", required=True, type=int, help="Number of rows N")
@click.option("--algorithm", default="greedy", show_default=True,
              type=click.Choice(["greedy", "random", "anneal"]))
@click.option("--seed", default=42, show_default=True, type=int)
@click.option("--budget", default=60.0, show_default=True, type=float,
              help="SA budget in seconds (only for anneal)")
@click.option("--output", "-o", default=None,
              help="Output witness JSON file path")
def construct(
    t_val: int, k_val: int, n_val: int, algorithm: str,
    seed: int, budget: float, output: str | None
) -> None:
    """Construct an SCA and optionally save as a witness file."""
    from .search.random_search import random_construct
    from .search.greedy import greedy_construct
    from .search.simulated_annealing import simulated_annealing
    from .verifier_fast import verify_sca_fast
    from .witness import make_witness

    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    if algorithm == "random":
        state = random_construct(t_val, k_val, n_val, rng)
    elif algorithm == "greedy":
        state = greedy_construct(t_val, k_val, n_val, rng)
    else:
        state = greedy_construct(t_val, k_val, n_val, rng)
        state = simulated_annealing(state, budget_seconds=budget, seed=seed)

    elapsed = time.perf_counter() - t0
    result = verify_sca_fast(state.rows.tolist(), t_val, k_val)

    _print(f"Algorithm : {algorithm}")
    _print(f"Runtime   : {elapsed:.2f}s")
    _print(f"Valid     : {result.is_valid}")
    _print(f"Uncovered : {state.uncovered_count}")
    _print(f"Singletons: {state.singleton_count}")

    if output:
        w = make_witness(state.rows, t_val, k_val, seed=seed)
        w.save(output)
        _print(f"Witness saved to {output}")
        _print(f"SHA-256: {w.canonical_hash()}")

    sys.exit(0 if result.is_valid else 1)


# ---------------------------------------------------------------------------
# scaforge group-orbit
# ---------------------------------------------------------------------------

@cli.command("group-orbit")
@click.option("--t", "t_val", required=True, type=int)
@click.option("--k", "k_val", required=True, type=int)
@click.option("--N", "n_val", required=True, type=int,
              help="Target number of rows (must be divisible by group order).")
@click.option("--budget", default=60.0, show_default=True, type=float,
              help="Wall-clock budget in seconds.")
@click.option("--output", "-o", default=None)
@click.option("--verbose", is_flag=True)
def group_orbit_cmd(
    t_val: int, k_val: int, n_val: int, budget: float,
    output: str | None, verbose: bool
) -> None:
    """Search for SCA(N; t, k) using group-orbit constructions (symmetry ladder).

    Tries groups of order 8, 4, 2 (for k=8) — smaller groups mean fewer
    seed rows.  Uses OR-Tools CP-SAT when available for exact set-cover;
    falls back to backtracking DLX.

    Example: scaforge group-orbit --t 4 --k 8 --N 40 --budget 120
    """
    from .search.group_orbit_search import group_orbit_search
    from .witness import make_witness

    t0 = time.perf_counter()
    state = group_orbit_search(t_val, k_val, n_val, budget, verbose=verbose)
    elapsed = time.perf_counter() - t0

    if state is None or state.uncovered_count != 0:
        _print("No valid group-orbit construction found within the budget.")
        sys.exit(1)

    _print(f"Valid SCA({state.N}; {t_val}, {k_val}) found in {elapsed:.1f}s")
    if output:
        w = make_witness(state.rows, t_val, k_val)
        w.save(output)
        _print(f"Witness saved to {output}  sha256={w.canonical_hash()}")
    sys.exit(0)


# ---------------------------------------------------------------------------
# scaforge exact-repair
# ---------------------------------------------------------------------------

@cli.command("exact-repair")
@click.argument("witness_file", type=click.Path(exists=True))
@click.option("--budget", default=300.0, show_default=True, type=float,
              help="Wall-clock budget in seconds.")
@click.option("--max-delete", default=5, show_default=True, type=int,
              help="Maximum number of rows to delete per repair attempt.")
@click.option("--top-k", default=20, show_default=True, type=int,
              help="Consider this many rows (lowest unique coverage) as deletion candidates. "
                   "Use 0 to consider all rows.")
@click.option("--output", "-o", default=None)
@click.option("--verbose", is_flag=True)
def exact_repair_cmd(
    witness_file: str, budget: float, max_delete: int, top_k: int,
    output: str | None, verbose: bool
) -> None:
    """Attempt to reduce a witness by one row using exact set-cover repair.

    Deletes r rows, then solves an ILP to find r-1 replacement rows that
    cover all newly-uncovered interactions.  Uses OR-Tools CP-SAT when
    available; falls back to a greedy permutation search.

    Example: scaforge exact-repair witness.json --budget 600 --output smaller.json
    """
    from .witness import Witness, make_witness
    from .coverage import full_recompute
    from .search.exact_repair import exact_repair

    w = Witness.from_file(witness_file)
    rows = np.array(w.rows, dtype=np.int64)
    state = full_recompute(rows, w.t, w.k)

    if state.uncovered_count != 0:
        _print(f"[red]Witness is not valid ({state.uncovered_count} missing interactions)[/red]"
               if _RICH else f"Witness is not valid.")
        sys.exit(1)

    _print(f"Starting: SCA({state.N}; {w.t}, {w.k})")
    t0 = time.perf_counter()
    top_k_actual = top_k if top_k > 0 else state.N
    result = exact_repair(state, budget_seconds=budget, max_delete=max_delete,
                          top_k_rows=top_k_actual, verbose=verbose)
    elapsed = time.perf_counter() - t0

    if result.N < state.N and result.uncovered_count == 0:
        _print(f"Improved: SCA({result.N}; {w.t}, {w.k}) in {elapsed:.1f}s")
        if output:
            wr = make_witness(result.rows, w.t, w.k)
            wr.save(output)
            _print(f"Witness saved to {output}  sha256={wr.canonical_hash()}")
        sys.exit(0)
    else:
        _print(f"No improvement found within {elapsed:.1f}s")
        sys.exit(1)


# ---------------------------------------------------------------------------
# scaforge close-near-miss
# ---------------------------------------------------------------------------

@cli.command("close-near-miss")
@click.argument("witness_file", type=click.Path(exists=True))
@click.option("--output", "-o", default=None)
@click.option("--verbose", is_flag=True)
def close_near_miss_cmd(witness_file: str, output: str | None, verbose: bool) -> None:
    """Try to close a near-miss (invalid SCA) with 1 or 2 row replacements.

    Reads an invalid witness (uncovered_count > 0) and searches for a single-row
    (or pair) substitution that simultaneously covers all missing interactions
    and all interactions uniquely covered by the replaced row(s).  Uses exact
    topological-sort — no external solvers needed.

    Example: scaforge close-near-miss near_miss.json --output closed.json
    """
    from .witness import Witness, make_witness
    from .coverage import full_recompute
    from .search.exact_repair import close_near_miss

    w = Witness.from_file(witness_file)
    rows = np.array(w.rows, dtype=np.int64)
    state = full_recompute(rows, w.t, w.k)

    if state.uncovered_count == 0:
        _print("Witness is already valid — nothing to close.")
        return

    _print(f"Near-miss: SCA({state.N}; {w.t}, {w.k}), "
           f"uncovered={state.uncovered_count}")
    t0 = time.perf_counter()
    result = close_near_miss(state, w.t, w.k, verbose=verbose)
    elapsed = time.perf_counter() - t0

    if result is not None and result.uncovered_count == 0:
        _print(f"Closed in {elapsed:.3f}s → valid SCA({result.N}; {w.t}, {w.k})")
        if output:
            wr = make_witness(result.rows, w.t, w.k)
            wr.save(output)
            _print(f"Witness saved to {output}  sha256={wr.canonical_hash()}")
        sys.exit(0)
    else:
        _print(f"No closure found in {elapsed:.3f}s")
        sys.exit(1)


# ---------------------------------------------------------------------------
# scaforge set-cover
# ---------------------------------------------------------------------------

@cli.command("set-cover")
@click.option("--t", "t_val", required=True, type=int)
@click.option("--k", "k_val", required=True, type=int)
@click.option("--upper-bound", "upper_n", required=True, type=int,
              help="Known upper bound on the optimal N.")
@click.option("--budget", default=600.0, show_default=True, type=float,
              help="Wall-clock budget in seconds.")
@click.option("--warm-start", "warm_file", default=None, type=click.Path(exists=True),
              help="Existing valid witness to use as a CP-SAT warm start.")
@click.option("--output", "-o", default=None)
@click.option("--verbose", is_flag=True)
def set_cover_cmd(
    t_val: int, k_val: int, upper_n: int, budget: float,
    warm_file: str | None, output: str | None, verbose: bool
) -> None:
    """Solve SCA(N; t, k) directly as a minimum set-cover ILP over all k! permutations.

    Requires OR-Tools (pip install ortools).  For t=4, k=8 this is 40 320
    Boolean variables and 1 680 coverage constraints — tractable for CP-SAT.

    Example: scaforge set-cover --t 4 --k 8 --upper-bound 41 --budget 3600
    """
    from .search.set_cover_ilp import set_cover_ilp
    from .coverage import full_recompute
    from .witness import Witness, make_witness

    warm_state = None
    if warm_file:
        w0 = Witness.from_file(warm_file)
        warm_state = full_recompute(np.array(w0.rows, dtype=np.int64), w0.t, w0.k)

    t0 = time.perf_counter()
    state = set_cover_ilp(
        t_val, k_val, upper_n, budget,
        warm_start_state=warm_state, verbose=verbose
    )
    elapsed = time.perf_counter() - t0

    if state is None:
        _print(f"No solution found within {elapsed:.1f}s")
        sys.exit(1)

    _print(f"Found SCA({state.N}; {t_val}, {k_val}) in {elapsed:.1f}s")
    if output:
        w = make_witness(state.rows, t_val, k_val)
        w.save(output)
        _print(f"Witness saved to {output}  sha256={w.canonical_hash()}")
    sys.exit(0)


# ---------------------------------------------------------------------------
# scaforge search
# ---------------------------------------------------------------------------

@cli.command()
@click.option("--config", "config_file", required=True, type=click.Path(exists=True))
@click.option("--output", "-o", default=None)
def search(config_file: str, output: str | None) -> None:
    """Run a search experiment from a YAML config file."""
    import yaml
    from .model import SearchConfig
    from .search.greedy import greedy_construct
    from .search.portfolio import portfolio_search
    from .search.simulated_annealing import simulated_annealing
    from .verifier_fast import verify_sca_fast
    from .witness import make_witness

    with open(config_file) as f:
        cfg_dict = yaml.safe_load(f)

    cfg = SearchConfig(**{k: v for k, v in cfg_dict.items() if k in SearchConfig.__dataclass_fields__})
    if cfg.workers < 1:
        raise click.ClickException("workers must be at least 1")

    t0 = time.perf_counter()

    if cfg.workers > 1:
        state = portfolio_search(
            cfg.t,
            cfg.k,
            cfg.N,
            budget_seconds=cfg.budget_seconds,
            workers=cfg.workers,
            base_seed=cfg.seed,
            num_greedy_candidates=cfg.num_greedy_candidates,
            T_init=cfg.T_init,
            cooling_rate=cfg.cooling_rate,
        )
    else:
        rng = np.random.default_rng(cfg.seed)
        init = greedy_construct(
            cfg.t, cfg.k, cfg.N, rng,
            num_candidates=cfg.num_greedy_candidates,
        )
        state = simulated_annealing(
            init, budget_seconds=cfg.budget_seconds,
            T_init=cfg.T_init, cooling_rate=cfg.cooling_rate, seed=cfg.seed,
        )

    elapsed = time.perf_counter() - t0
    result = verify_sca_fast(state.rows.tolist(), cfg.t, cfg.k)

    _print(f"t={cfg.t} k={cfg.k} N={cfg.N}  uncovered={state.uncovered_count}  "
           f"singletons={state.singleton_count}  valid={result.is_valid}  "
           f"time={elapsed:.1f}s")

    if output and result.is_valid:
        w = make_witness(state.rows, cfg.t, cfg.k, seed=cfg.seed)
        w.save(output)
        _print(f"Witness: {output}  sha256={w.canonical_hash()}")


# ---------------------------------------------------------------------------
# scaforge campaign
# ---------------------------------------------------------------------------

@cli.command()
@click.option("--t", "t_val", required=True, type=int)
@click.option("--k", "k_val", required=True, type=int)
@click.option("--start-N", "start_n", required=True, type=int)
@click.option("--workers", default=1, show_default=True, type=click.IntRange(min=1))
@click.option("--budget", default=300.0, show_default=True, type=float,
              help="Budget per N-value in seconds")
@click.option("--seed", default=42, show_default=True, type=int)
def campaign(t_val: int, k_val: int, start_n: int, workers: int, budget: float, seed: int) -> None:
    """Run a full N-reduction campaign."""
    from .agent.orchestrator import run_campaign
    run_campaign(t_val, k_val, start_n, budget_per_N=budget, workers=workers, base_seed=seed)


# ---------------------------------------------------------------------------
# scaforge auto
# ---------------------------------------------------------------------------

@cli.command()
@click.option("--budget", "budget_minutes", default=60.0, show_default=True, type=float,
              help="Total time budget in minutes.")
@click.option("--t-min", default=2, show_default=True, type=int)
@click.option("--t-max", default=3, show_default=True, type=int)
@click.option("--k-min", default=4, show_default=True, type=int)
@click.option("--k-max", default=10, show_default=True, type=int)
@click.option("--strategy", default="breadth", show_default=True,
              type=click.Choice(["breadth", "depth", "priority"]),
              help="breadth=equal time per pair, depth=full budget per pair, "
                   "priority=more time for harder pairs.")
@click.option("--workers", default=1, show_default=True, type=click.IntRange(min=1),
              help="Independent worker processes per search task.")
@click.option("--seed", default=42, show_default=True, type=int)
def auto(
    budget_minutes: float,
    t_min: int, t_max: int,
    k_min: int, k_max: int,
    strategy: str,
    workers: int,
    seed: int,
) -> None:
    """Run a self-scheduling experiment session within a time budget.

    Automatically builds a job queue from the (t, k) grid, looks up
    the best known starting N for each pair, allocates time, and runs
    campaigns until the budget is exhausted.

    Example: scaforge auto --budget 60 --t-min 2 --t-max 3 --k-min 4 --k-max 12
    """
    from .agent.auto_scheduler import run_auto
    run_auto(
        budget_minutes=budget_minutes,
        t_min=t_min, t_max=t_max,
        k_min=k_min, k_max=k_max,
        strategy=strategy,
        workers=workers,
        base_seed=seed,
        on_event=_print,
    )


# ---------------------------------------------------------------------------
# scaforge benchmark
# ---------------------------------------------------------------------------

@cli.command()
@click.argument("config_file", type=click.Path(exists=True))
def benchmark(config_file: str) -> None:
    """Run a benchmark suite from a YAML config file."""
    import yaml
    with open(config_file) as f:
        cfg = yaml.safe_load(f)

    instances = cfg.get("instances", [])
    _print(f"Running {len(instances)} benchmark instances...")

    for inst in instances:
        ctx = click.Context(search)
        ctx.invoke(search, config_file=config_file, output=None)


# ---------------------------------------------------------------------------
# scaforge leaderboard
# ---------------------------------------------------------------------------

@cli.command()
def leaderboard() -> None:
    """Show the current leaderboard."""
    from .agent.leaderboard import load_leaderboard
    entries = load_leaderboard()

    if not entries:
        _print("Leaderboard is empty.")
        return

    if _RICH:
        table = Table(title="SCAForge Leaderboard")
        for col in ["t", "k", "N", "uncovered", "singletons", "algorithm", "verified"]:
            table.add_column(col)
        for e in sorted(entries, key=lambda x: (x.t, x.k, x.N)):
            table.add_row(
                str(e.t), str(e.k), str(e.N),
                str(e.best_uncovered), str(e.best_singletons),
                e.algorithm, str(e.verified),
            )
        _console.print(table)
    else:
        print(f"{'t':>3} {'k':>3} {'N':>4} {'uncov':>6} {'sing':>6} {'alg':<15} {'ver'}")
        for e in sorted(entries, key=lambda x: (x.t, x.k, x.N)):
            print(f"{e.t:>3} {e.k:>3} {e.N:>4} {e.best_uncovered:>6} "
                  f"{e.best_singletons:>6} {e.algorithm:<15} {e.verified}")


# ---------------------------------------------------------------------------
# scaforge bounds
# ---------------------------------------------------------------------------

@cli.group()
def bounds() -> None:
    """Manage the bounds database."""


@bounds.command("show")
@click.option("--t", "t_val", default=None, type=int, help="Filter by t")
def bounds_show(t_val: int | None) -> None:
    """Show entries from the bounds database."""
    from .bounds import load_bounds
    entries = load_bounds()
    if t_val is not None:
        entries = [e for e in entries if e.t == t_val]

    if _RICH:
        table = Table(title="Bounds Database")
        for col in ["t", "k", "upper_bound", "lower_bound", "source", "year", "status"]:
            table.add_column(col)
        for e in sorted(entries, key=lambda x: (x.t, x.k)):
            table.add_row(
                str(e.t), str(e.k), str(e.best_upper_bound),
                str(e.lower_bound or "?"),
                e.source_title[:40], str(e.source_year or "?"), e.status,
            )
        _console.print(table)
    else:
        for e in sorted(entries, key=lambda x: (x.t, x.k)):
            print(f"t={e.t} k={e.k} UB={e.best_upper_bound} LB={e.lower_bound or '?'} "
                  f"src={e.source_title[:30]!r} status={e.status}")


# ---------------------------------------------------------------------------
# scaforge witness
# ---------------------------------------------------------------------------

@cli.group("witness")
def witness_grp() -> None:
    """Witness file utilities."""


@witness_grp.command("canonicalize")
@click.argument("witness_file", type=click.Path(exists=True))
@click.option("--output", "-o", default=None)
def witness_canonicalize(witness_file: str, output: str | None) -> None:
    """Canonicalize a witness and print its hash."""
    from .witness import Witness
    w = Witness.from_file(witness_file)
    _print(f"SHA-256 (canonical): {w.canonical_hash()}")
    if output:
        import copy
        wc = copy.deepcopy(w)
        wc.rows = w.canonical_rows()
        wc.save(output)
        _print(f"Canonical witness saved to {output}")


# ---------------------------------------------------------------------------
# scaforge dashboard
# ---------------------------------------------------------------------------

@cli.command()
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", default=7860, show_default=True, type=int)
@click.option("--no-browser", is_flag=True, help="Don't open browser automatically.")
def dashboard(host: str, port: int, no_browser: bool) -> None:
    """Launch the SCAForge web dashboard."""
    try:
        import gradio as gr
        from .dashboard import build_app
    except ImportError as exc:
        _print(f"[red]Dashboard requires gradio and matplotlib: pip install gradio matplotlib[/red]" if _RICH else f"Error: {exc}")
        raise SystemExit(1) from exc
    app = build_app()
    app.launch(server_name=host, server_port=port, inbrowser=not no_browser, theme=gr.themes.Soft())


# ---------------------------------------------------------------------------
# scaforge analyze
# ---------------------------------------------------------------------------

@cli.command()
@click.argument("witness_file", type=click.Path(exists=True))
def analyze(witness_file: str) -> None:
    """Analyse a witness file and print structural statistics."""
    from .witness import Witness
    from .coverage import full_recompute
    from .analysis.structure import summary
    import json

    w = Witness.from_file(witness_file)
    rows = np.array(w.rows, dtype=np.int64)
    state = full_recompute(rows, w.t, w.k)
    s = summary(state)
    _print(json.dumps(s, indent=2))
