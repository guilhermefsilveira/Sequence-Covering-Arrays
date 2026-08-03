"""
SCAForge Web Dashboard — Gradio-based UI.

Run with:
    scaforge dashboard
or directly:
    python -m scaforge.dashboard
"""
from __future__ import annotations

import threading
import time
from typing import Iterator

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import gradio as gr


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_analysis_plots(state, title_suffix: str = "") -> plt.Figure:
    from scaforge.analysis.structure import (
        coverage_histogram, unique_coverage_per_row, kendall_tau_matrix,
    )
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))

    hist = coverage_histogram(state)
    axes[0].bar(list(hist.keys()), list(hist.values()), color="steelblue")
    axes[0].set_xlabel("Coverage count")
    axes[0].set_ylabel("Interactions")
    axes[0].set_title(f"Coverage histogram{title_suffix}")

    uc = unique_coverage_per_row(state)
    axes[1].bar(range(state.N), uc, color="coral")
    axes[1].set_xlabel("Row index")
    axes[1].set_ylabel("Unique interactions covered")
    axes[1].set_title("Unique coverage per row")

    D = kendall_tau_matrix(state)
    im = axes[2].imshow(D, vmin=0, vmax=1, cmap="viridis")
    plt.colorbar(im, ax=axes[2])
    axes[2].set_title("Kendall tau distance matrix")

    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Tab: Construct
# ---------------------------------------------------------------------------

def run_construct(
    t: int, k: int, N: int, algorithm: str, budget: float, seed: int
) -> tuple[str, plt.Figure, pd.DataFrame]:
    from scaforge.search.greedy import greedy_construct
    from scaforge.search.simulated_annealing import simulated_annealing
    from scaforge.verifier_fast import verify_sca_fast

    rng = np.random.default_rng(int(seed))
    t0 = time.perf_counter()

    state = greedy_construct(t, k, N, rng)
    if algorithm == "anneal":
        state = simulated_annealing(state, budget_seconds=float(budget), seed=int(seed))

    elapsed = time.perf_counter() - t0
    result = verify_sca_fast(state.rows.tolist(), t, k)

    status = "✅ VALID" if result.is_valid else "❌ INVALID"
    summary = (
        f"**Status**: {status}  \n"
        f"**Algorithm**: {algorithm}  \n"
        f"**Runtime**: {elapsed:.2f}s  \n"
        f"**Uncovered interactions**: {state.uncovered_count}  \n"
        f"**Singleton coverage**: {state.singleton_count}  "
    )

    fig = _build_analysis_plots(state, title_suffix=f" — SCA({N}; {t}, {k})")

    rows_df = pd.DataFrame(
        state.rows.tolist(),
        columns=[f"pos_{i}" for i in range(k)],
    )
    rows_df.index.name = "row"

    return summary, fig, rows_df


# ---------------------------------------------------------------------------
# Tab: Verify & Analyze
# ---------------------------------------------------------------------------

def run_verify(
    witness_file, use_reference: bool
) -> tuple[str, plt.Figure | None, pd.DataFrame | None]:
    from scaforge.coverage import full_recompute
    from scaforge.verifier_reference import verify_sca as ref_verify
    from scaforge.verifier_fast import verify_sca_fast_full
    from scaforge.witness import Witness

    if witness_file is None:
        return "⚠️ Please upload a witness JSON file.", None, None

    try:
        path = witness_file.name if hasattr(witness_file, "name") else str(witness_file)
        w = Witness.from_file(path)
    except Exception as exc:
        return f"❌ Error loading witness: {exc}", None, None

    if use_reference:
        result = ref_verify(w.rows, w.t, w.k)
    else:
        result = verify_sca_fast_full(w.rows, w.t, w.k)

    status = "✅ VALID" if result.is_valid else "❌ INVALID"
    sha = w.canonical_hash() if result.is_valid else "—"
    summary = (
        f"**Status**: {status}  \n"
        f"**SCA**: ({w.N}; {w.t}, {w.k})  \n"
        f"**Missing interactions**: {result.missing_count}  \n"
        f"**SHA-256**: `{sha}`  "
    )

    if not result.is_valid:
        return summary, None, None

    state = full_recompute(w.rows, w.t, w.k)
    fig = _build_analysis_plots(state, title_suffix=f" — SCA({w.N}; {w.t}, {w.k})")

    rows_df = pd.DataFrame(
        w.rows,
        columns=[f"pos_{i}" for i in range(w.k)],
    )
    rows_df.index.name = "row"

    return summary, fig, rows_df


# ---------------------------------------------------------------------------
# Tab: Leaderboard
# ---------------------------------------------------------------------------

def get_leaderboard() -> pd.DataFrame:
    from scaforge.agent.leaderboard import load_leaderboard
    entries = load_leaderboard()
    if not entries:
        return pd.DataFrame(
            columns=["t", "k", "N", "best_uncovered", "best_singletons",
                     "algorithm", "verified", "timestamp"]
        )
    return pd.DataFrame([
        {
            "t": e.t,
            "k": e.k,
            "N": e.N,
            "best_uncovered": e.best_uncovered,
            "best_singletons": e.best_singletons,
            "algorithm": e.algorithm,
            "verified": "✅" if e.verified else "—",
            "timestamp": (e.timestamp_utc[:10] if e.timestamp_utc else ""),
        }
        for e in entries
    ])


# ---------------------------------------------------------------------------
# Tab: Known Bounds
# ---------------------------------------------------------------------------

def get_bounds() -> pd.DataFrame:
    from scaforge.bounds import load_bounds
    entries = load_bounds()
    if not entries:
        return pd.DataFrame(
            columns=["t", "k", "upper_bound", "lower_bound", "source", "year", "status"]
        )
    return pd.DataFrame([
        {
            "t": e.t,
            "k": e.k,
            "upper_bound": e.best_upper_bound,
            "lower_bound": e.lower_bound if e.lower_bound is not None else "—",
            "source": (e.source_title[:55] + "…" if len(e.source_title) > 55 else e.source_title),
            "year": e.source_year or "",
            "status": e.status,
            "notes": (e.notes[:60] + "…" if len(e.notes) > 60 else e.notes),
        }
        for e in entries
    ])


# ---------------------------------------------------------------------------
# Tab: Auto Experiment
# ---------------------------------------------------------------------------

def run_auto_streaming(
    budget_minutes: float,
    t_min: int, t_max: int,
    k_min: int, k_max: int,
    strategy: str,
    seed: int,
) -> Iterator[tuple[str, pd.DataFrame]]:
    from scaforge.agent.auto_scheduler import run_auto

    log_lines: list[str] = []
    done = threading.Event()
    final_results: list = []

    def on_event(msg: str) -> None:
        log_lines.append(msg)

    def _worker() -> None:
        rs = run_auto(
            budget_minutes=budget_minutes,
            t_min=int(t_min), t_max=int(t_max),
            k_min=int(k_min), k_max=int(k_max),
            strategy=strategy,
            base_seed=int(seed),
            on_event=on_event,
        )
        final_results.extend(rs)
        done.set()

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()

    last_len = 0
    while not done.is_set():
        time.sleep(0.5)
        if len(log_lines) != last_len:
            last_len = len(log_lines)
            df = pd.DataFrame(final_results or [], columns=["t","k","best_N","valid","record","runtime_seconds"]) if final_results else pd.DataFrame()
            yield "\n".join(log_lines), df

    # Final yield with complete results
    df = pd.DataFrame([
        {
            "t": r.t, "k": r.k,
            "best_N": r.best_N,
            "record": "🏆" if r.record else "—",
            "runtime_min": f"{r.runtime_seconds/60:.1f}",
        }
        for r in final_results
    ]) if final_results else pd.DataFrame()
    yield "\n".join(log_lines), df


# ---------------------------------------------------------------------------
# App layout
# ---------------------------------------------------------------------------

def build_app() -> gr.Blocks:
    with gr.Blocks(title="SCAForge") as demo:
        gr.Markdown(
            "# SCAForge\n"
            "**AI-Guided Search for Sequence Covering Array Bounds**"
        )

        with gr.Tabs():

            # ── About ──────────────────────────────────────────────────────
            with gr.Tab("📖 About"):
                gr.Markdown("""
## What is a Sequence Covering Array?

Imagine you are testing software that reacts to events — button presses, network
packets, sensor readings. Each event can happen in many orders. A **Sequence
Covering Array** is the *smallest* set of test cases (permutations) that
guarantees every possible ordering of every small group of `t` events appears
at least once.

An **`SCA(N; t, k)`** is a set of `N` permutations of `k` symbols such that
every ordered `t`-tuple of distinct symbols appears as a **subsequence** in at
least one row.

---

## Key parameters

| Parameter | Meaning | Typical range |
|-----------|---------|---------------|
| `k` | Number of symbols (events / items) | 3 – 20+ |
| `t` | Strength — every ordering of every `t`-subset must appear | 2 – 4 |
| `N` | Number of rows (permutations / test cases) | t! – hundreds |
| `SCAN(t, k)` | Minimum possible `N` — the open research problem | — |

---

## Worked example — SCA(2 ; 2, 3)

With `k = 3` symbols and strength `t = 2`, there are **6 ordered pairs** to cover:
`(0,1)`, `(1,0)`, `(0,2)`, `(2,0)`, `(1,2)`, `(2,1)`.

A pair `(a, b)` is *covered* by a permutation if `a` appears **left of** `b`.

```
Row 0:  0  1  2    covers (0,1)  (0,2)  (1,2)
Row 1:  2  1  0    covers (2,1)  (2,0)  (1,0)
```

All 6 pairs appear ✅ — so these 2 rows form a valid `SCA(2; 2, 3)`.  
Since you can't cover all 6 pairs with just 1 row, **SCAN(2, 3) = 2**.

---

## How the search works

```
1. GREEDY INIT     Build N rows, each time picking the permutation that
                   covers the most still-uncovered interactions.

2. SIMULATED       Swap two positions in one row at a time.  Accept
   ANNEALING       improvements (and occasionally worse moves to escape
                   local optima).  Uses fast differential evaluation.

3. DESTROY &       Delete the least-useful row.  Repair the N-1 rows
   REPAIR          with SA.  If valid, we found SCA(N-1; t, k)! Repeat.

4. VERIFY          Two independent verifiers must both confirm the result.

5. SAVE WITNESS    Store the proven construction as a signed JSON file.
```

The **Auto tab** wraps this loop across a whole grid of `(t, k)` pairs and
allocates your time budget automatically.

---

## Result status vocabulary

| Status | Meaning |
|--------|---------|
| `valid_construction` | Both verifiers confirmed |
| `internal_best` | Best N found by SCAForge for this (t, k) |
| `candidate_record` | Smaller N than current bounds.csv entry |
| `literature_checked_candidate` | Human confirmed no newer published result |
| `new_upper_bound` | Use only in a paper, after supervisor review |

---

## CLI quick reference

```bash
# Construct a single SCA
scaforge construct --t 2 --k 5 --N 5 --algorithm anneal --budget 10

# Let auto-scheduler fill a time budget across multiple (t,k) pairs
scaforge auto --budget 30 --t-min 2 --t-max 3 --k-min 4 --k-max 10

# Run a targeted campaign to try to reduce N
scaforge campaign --t 3 --k 10 --start-N 9 --budget 300

# Verify a saved witness file
scaforge verify witnesses/verified/example.json --reference
```
""")

            # ── Construct ──────────────────────────────────────────────────
            with gr.Tab("🔨 Construct"):
                gr.Markdown(
                    "Build an SCA(`N`; `t`, `k`) using greedy initialisation "
                    "optionally followed by simulated annealing."
                )
                with gr.Row():
                    with gr.Column(scale=1, min_width=260):
                        c_t = gr.Slider(1, 5, value=2, step=1, label="Strength  t")
                        c_k = gr.Slider(2, 20, value=5, step=1, label="Symbols  k")
                        c_N = gr.Slider(1, 50, value=5, step=1, label="Rows  N")
                        c_algo = gr.Radio(
                            ["greedy", "anneal"], value="anneal", label="Algorithm"
                        )
                        c_budget = gr.Slider(
                            1, 120, value=10, step=1, label="SA budget (seconds)"
                        )
                        c_seed = gr.Number(value=42, label="Random seed", precision=0)
                        c_btn = gr.Button("Construct", variant="primary")
                    with gr.Column(scale=3):
                        c_summary = gr.Markdown()
                        c_plot = gr.Plot(label="Analysis plots")
                        c_rows = gr.Dataframe(label="Constructed permutations")

                c_btn.click(
                    run_construct,
                    inputs=[c_t, c_k, c_N, c_algo, c_budget, c_seed],
                    outputs=[c_summary, c_plot, c_rows],
                )

            # ── Verify & Analyze ───────────────────────────────────────────
            with gr.Tab("🔍 Verify & Analyze"):
                gr.Markdown(
                    "Upload a witness `.json` file to verify correctness "
                    "and inspect structural statistics."
                )
                with gr.Row():
                    with gr.Column(scale=1, min_width=260):
                        v_file = gr.File(
                            label="Witness JSON", file_types=[".json"]
                        )
                        v_ref = gr.Checkbox(
                            label="Use reference verifier (authoritative, slower)"
                        )
                        v_btn = gr.Button("Verify & Analyze", variant="primary")
                    with gr.Column(scale=3):
                        v_summary = gr.Markdown()
                        v_plot = gr.Plot(label="Analysis plots")
                        v_rows = gr.Dataframe(label="Permutation rows")

                v_btn.click(
                    run_verify,
                    inputs=[v_file, v_ref],
                    outputs=[v_summary, v_plot, v_rows],
                )

            # ── Leaderboard ────────────────────────────────────────────────
            with gr.Tab("🏆 Leaderboard"):
                gr.Markdown("Best results found by SCAForge per `(t, k, N)` triple.")
                lb_btn = gr.Button("Refresh", variant="secondary")
                lb_table = gr.Dataframe(interactive=False)
                lb_btn.click(get_leaderboard, outputs=lb_table)
                demo.load(get_leaderboard, outputs=lb_table)

            # ── Known Bounds ───────────────────────────────────────────────
            with gr.Tab("📊 Known Bounds"):
                gr.Markdown("Published upper bounds for `SCAN(t, k)` from `data/bounds.csv`.")
                bounds_btn = gr.Button("Refresh", variant="secondary")
                bounds_table = gr.Dataframe(interactive=False)
                bounds_btn.click(get_bounds, outputs=bounds_table)
                demo.load(get_bounds, outputs=bounds_table)

            # ── Auto Experiment ────────────────────────────────────────────
            with gr.Tab("🤖 Auto"):
                gr.Markdown(
                    "Set a time budget and let SCAForge automatically schedule "
                    "and run experiments across a grid of `(t, k)` pairs."
                )
                with gr.Row():
                    with gr.Column(scale=1, min_width=280):
                        a_budget = gr.Slider(
                            1, 480, value=30, step=1, label="Total budget (minutes)"
                        )
                        with gr.Row():
                            a_t_min = gr.Slider(1, 5, value=2, step=1, label="t min")
                            a_t_max = gr.Slider(1, 5, value=3, step=1, label="t max")
                        with gr.Row():
                            a_k_min = gr.Slider(2, 30, value=4, step=1, label="k min")
                            a_k_max = gr.Slider(2, 30, value=10, step=1, label="k max")
                        a_strategy = gr.Dropdown(
                            ["breadth", "depth", "priority"],
                            value="breadth",
                            label="Strategy",
                            info=(
                                "breadth = equal time per pair  |  "
                                "depth = full budget per pair  |  "
                                "priority = more time for harder pairs"
                            ),
                        )
                        a_seed = gr.Number(value=42, label="Random seed", precision=0)
                        a_btn = gr.Button("▶ Start Auto Session", variant="primary")
                    with gr.Column(scale=3):
                        a_log = gr.Textbox(
                            label="Live progress log",
                            lines=20,
                            interactive=False,
                            autoscroll=True,
                        )
                        a_results = gr.Dataframe(
                            label="Session results",
                            interactive=False,
                        )

                a_btn.click(
                    run_auto_streaming,
                    inputs=[a_budget, a_t_min, a_t_max, a_k_min, a_k_max, a_strategy, a_seed],
                    outputs=[a_log, a_results],
                )

            # ── Test Suite ─────────────────────────────────────────────────
            with gr.Tab("🧪 Tests"):
                gr.Markdown(
                    "**Section 1** — run the built-in correctness test suite (pytest).  \n"
                    "**Section 2** — benchmark algorithms on a custom grid of `(t, k, N)` instances."
                )

                # ── Correctness tests ──────────────────────────────────────
                gr.Markdown("### Correctness tests")
                gr.Markdown(
                    "Runs `pytest tests/` — the full unit and property-based test suite.  \n"
                    "All 56 tests must pass before any result can be trusted."
                )
                pytest_btn = gr.Button("▶ Run pytest", variant="primary")
                pytest_out = gr.Textbox(label="Output", lines=18, interactive=False, autoscroll=True)

                def run_pytest() -> Iterator[str]:
                    import subprocess, sys
                    proj = str(
                        __import__("pathlib").Path(__file__).parent.parent.parent.parent
                    )
                    proc = subprocess.Popen(
                        [sys.executable, "-m", "pytest", "tests/", "-v", "--tb=short",
                         "--no-header"],
                        cwd=proj,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        bufsize=1,
                    )
                    buf = ""
                    for line in proc.stdout:
                        buf += line
                        yield buf
                    proc.wait()
                    suffix = "\n✅ All tests passed!" if proc.returncode == 0 else "\n❌ Some tests failed."
                    yield buf + suffix

                pytest_btn.click(run_pytest, outputs=pytest_out)

                gr.Markdown("---")

                # ── Algorithm benchmark ────────────────────────────────────
                gr.Markdown("### Algorithm benchmark")
                gr.Markdown(
                    "Define a grid of `(t, k, N)` instances and compare algorithms side-by-side.  \n"
                    "Each cell shows ✅ (valid SCA found) or ❌ (not found within budget)."
                )
                with gr.Row():
                    with gr.Column(scale=1, min_width=260):
                        bm_t = gr.Slider(1, 5, value=2, step=1, label="Strength t")
                        with gr.Row():
                            bm_k_min = gr.Slider(2, 15, value=3, step=1, label="k min")
                            bm_k_max = gr.Slider(2, 15, value=6, step=1, label="k max")
                        bm_N_mode = gr.Radio(
                            ["auto (from bounds)", "fixed"],
                            value="auto (from bounds)",
                            label="N selection",
                        )
                        bm_N_fixed = gr.Number(value=6, label="Fixed N (only if above = fixed)", precision=0)
                        bm_algos = gr.CheckboxGroup(
                            ["greedy", "anneal", "tabu"],
                            value=["greedy", "anneal"],
                            label="Algorithms to compare",
                        )
                        bm_budget = gr.Slider(1, 60, value=5, step=1, label="Budget per run (seconds)")
                        bm_seed = gr.Number(value=42, label="Random seed", precision=0)
                        bm_btn = gr.Button("▶ Run benchmark", variant="primary")
                    with gr.Column(scale=3):
                        bm_log = gr.Textbox(label="Progress", lines=8, interactive=False, autoscroll=True)
                        bm_table = gr.Dataframe(label="Results", interactive=False)

                def run_benchmark(
                    t: int, k_min: int, k_max: int,
                    N_mode: str, N_fixed: int,
                    algos: list[str], budget: float, seed: int,
                ) -> Iterator[tuple[str, pd.DataFrame]]:
                    import numpy as np
                    from scaforge.search.greedy import greedy_construct
                    from scaforge.search.simulated_annealing import simulated_annealing
                    from scaforge.verifier_fast import verify_sca_fast
                    from scaforge.bounds import load_bounds
                    from scaforge.agent.auto_scheduler import _fallback_start_N

                    bounds_map = {(e.t, e.k): e.best_upper_bound for e in load_bounds()}
                    rows_data: list[dict] = []
                    log_lines: list[str] = []

                    def _emit(msg: str) -> None:
                        log_lines.append(msg)

                    for k in range(int(k_min), int(k_max) + 1):
                        if N_mode == "fixed":
                            N = int(N_fixed)
                        else:
                            N = bounds_map.get((int(t), k), _fallback_start_N(int(t), k))

                        row: dict = {"t": int(t), "k": k, "N": N}

                        for algo in algos:
                            _emit(f"t={int(t)} k={k} N={N}  algorithm={algo} ...")
                            yield "\n".join(log_lines), pd.DataFrame(rows_data)

                            rng = np.random.default_rng(int(seed))
                            t0 = time.perf_counter()
                            try:
                                state = greedy_construct(int(t), k, N, rng)
                                if algo in ("anneal", "tabu"):
                                    state = simulated_annealing(
                                        state, budget_seconds=float(budget), seed=int(seed)
                                    )
                                result = verify_sca_fast(state.rows.tolist(), int(t), k)
                                elapsed = time.perf_counter() - t0
                                status = f"✅ {elapsed:.1f}s" if result.is_valid else f"❌ {elapsed:.1f}s"
                            except Exception as exc:
                                status = f"💥 {exc}"
                            row[algo] = status

                        rows_data.append(row)
                        _emit(f"  → done")
                        yield "\n".join(log_lines), pd.DataFrame(rows_data)

                    _emit("\n✅ Benchmark complete.")
                    yield "\n".join(log_lines), pd.DataFrame(rows_data)

                bm_btn.click(
                    run_benchmark,
                    inputs=[bm_t, bm_k_min, bm_k_max, bm_N_mode, bm_N_fixed,
                            bm_algos, bm_budget, bm_seed],
                    outputs=[bm_log, bm_table],
                )

    return demo


def main() -> None:
    app = build_app()
    app.launch(inbrowser=True, theme=gr.themes.Soft())


if __name__ == "__main__":
    main()
