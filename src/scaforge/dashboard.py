"""
SCAForge Web Dashboard — Gradio-based UI.

Run with:
    scaforge dashboard
or directly:
    python -m scaforge.dashboard
"""
from __future__ import annotations

import os
import secrets
import threading
import time
from itertools import combinations, islice
from pathlib import Path
from typing import Iterator

import matplotlib

matplotlib.use("Agg")
import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _random_seed() -> int:
    return secrets.randbelow(2**31)


def _seed_for_run(current_seed: int, generate_fresh: bool) -> int:
    return _random_seed() if generate_fresh else int(current_seed)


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

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def get_saved_result_choices() -> list[tuple[str, str]]:
    """Return saved SCAForge witnesses as (label, path) dropdown choices."""
    from scaforge.witness import Witness

    choices: list[tuple[str, str]] = []
    for path in (_PROJECT_ROOT / "witnesses").glob("**/*.json"):
        try:
            witness = Witness.from_file(str(path))
        except (OSError, ValueError):
            continue
        category = path.parent.name.replace("_", " ").title()
        label = f"SCA({witness.N}; {witness.t}, {witness.k}) · {category} · {path.name}"
        choices.append((label, str(path)))
    return sorted(choices, key=lambda choice: choice[0])


def refresh_saved_result_choices() -> gr.Dropdown:
    return gr.Dropdown(choices=get_saved_result_choices())


def run_verify(
    saved_result: str | None, witness_file, use_reference: bool
) -> tuple[str, plt.Figure | None, pd.DataFrame | None, dict | None]:
    from scaforge.coverage import full_recompute
    from scaforge.verifier_fast import verify_sca_fast_full
    from scaforge.verifier_reference import verify_sca as ref_verify
    from scaforge.witness import Witness

    if witness_file is None and not saved_result:
        return (
            "⚠️ Choose a saved SCAForge result or upload a witness JSON file.",
            None,
            None,
            None,
        )

    try:
        path = (
            witness_file.name if hasattr(witness_file, "name")
            else str(witness_file) if witness_file is not None
            else saved_result
        )
        w = Witness.from_file(path)
    except Exception as exc:
        return f"❌ Error loading witness: {exc}", None, None, None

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
        return summary, None, None, w.to_dict()

    state = full_recompute(w.rows, w.t, w.k)
    fig = _build_analysis_plots(state, title_suffix=f" — SCA({w.N}; {w.t}, {w.k})")

    rows_df = pd.DataFrame(
        w.rows,
        columns=[f"pos_{i}" for i in range(w.k)],
    )
    rows_df.index.name = "row"

    return summary, fig, rows_df, w.to_dict()


def _selected_table_row(evt: gr.SelectData) -> int:
    return int(evt.index[0] if isinstance(evt.index, (tuple, list)) else evt.index)


def _subsequence_coverage_count(rows: list[list[int]], sequence: tuple[int, ...]) -> int:
    count = 0
    for row in rows:
        positions = {symbol: position for position, symbol in enumerate(row)}
        if all(
            positions[sequence[index]] < positions[sequence[index + 1]]
            for index in range(len(sequence) - 1)
        ):
            count += 1
    return count


def get_row_subsequences(
    witness_data: dict | None, evt: gr.SelectData
) -> tuple[str, pd.DataFrame, int, str]:
    """List every ordered t-subsequence covered by the selected witness row."""
    if not witness_data:
        return "_Verify a witness first._", pd.DataFrame(), 0, ""

    row_index = _selected_table_row(evt)
    row = witness_data["rows"][row_index]
    rows = witness_data["rows"]
    t = witness_data["t"]
    records = []
    for positions in combinations(range(len(row)), t):
        sequence = tuple(row[position] for position in positions)
        coverage_count = _subsequence_coverage_count(rows, sequence)
        records.append(
            {
                "positions": " ".join(str(position) for position in positions),
                f"ordered {t}-subsequence": " ".join(map(str, sequence)),
                "covered by rows": coverage_count,
                "unique to this row": "Yes" if coverage_count == 1 else "No",
            }
        )
    unique_count = sum(record["covered by rows"] == 1 for record in records)
    necessity = (
        "**Necessary row:** removing it would uncover at least one subsequence."
        if unique_count
        else "**Redundant row:** it can be removed without losing SCA coverage."
    )
    detail = (
        f"### Row {row_index}\n"
        f"Permutation: `{' '.join(str(symbol) for symbol in row)}`  \n"
        f"Covers **{len(records)}** ordered {t}-subsequences; "
        f"**{unique_count}** are unique to this row.  \n"
        f"{necessity} "
        "Select one below to highlight it."
    )
    return detail, pd.DataFrame(records), row_index, ""


def highlight_row_subsequence(
    witness_data: dict | None, row_index: int, evt: gr.SelectData
) -> str:
    """Highlight one selected t-subsequence within its complete permutation row."""
    if not witness_data:
        return ""

    row = witness_data["rows"][int(row_index)]
    t = witness_data["t"]
    subsequence_index = _selected_table_row(evt)
    positions = next(islice(combinations(range(len(row)), t), subsequence_index, None))
    highlighted_positions = set(positions)
    sequence = tuple(row[position] for position in positions)
    coverage_count = _subsequence_coverage_count(witness_data["rows"], sequence)
    is_unique = coverage_count == 1
    highlight_color = "#bbf7d0" if is_unique else "#fef08a"
    symbols = "".join(
        (
            f'<mark style="padding: 0.35rem 0.5rem; border-radius: 4px; '
            f'font-weight: 700; background: {highlight_color};">{symbol}</mark>'
            if position in highlighted_positions
            else f'<span style="padding: 0.35rem 0.5rem;">{symbol}</span>'
        )
        for position, symbol in enumerate(row)
    )
    return (
        f'<p><strong>{"Unique to this row" if is_unique else f"Covered by {coverage_count} rows"}'
        '</strong></p><div style="display: flex; gap: 0.25rem; align-items: center; '
        f'font-size: 1.1rem; font-family: monospace;">{symbols}</div>'
    )


def _remove_redundant_rows(
    rows: list[list[int]], t: int, k: int
) -> tuple[object, list[int]]:
    """Greedily remove zero-unique rows, rechecking after every deletion."""
    from scaforge.coverage import full_recompute, remove_row, row_unique_coverage

    state = full_recompute(rows, t, k)
    if state.uncovered_count:
        raise ValueError("The input is not a valid SCA.")

    original_indices = list(range(state.N))
    removed_indices: list[int] = []
    while state.N > 1:
        redundant_index = next(
            (
                row_index
                for row_index in range(state.N)
                if row_unique_coverage(state, row_index) == 0
            ),
            None,
        )
        if redundant_index is None:
            break
        removed_indices.append(original_indices.pop(redundant_index))
        state = remove_row(state, redundant_index)
    return state, removed_indices


def optimize_verified_witness(
    witness_data: dict | None,
) -> tuple[str, str | None, gr.Dropdown]:
    """Remove provably redundant rows and save a separately verified witness."""
    from scaforge.verifier_fast import verify_sca_fast_full
    from scaforge.verifier_reference import verify_sca as ref_verify
    from scaforge.witness import Witness, make_witness

    if not witness_data:
        return "⚠️ Verify a witness first.", None, refresh_saved_result_choices()

    witness = Witness.from_dict(witness_data)
    try:
        reduced, removed_indices = _remove_redundant_rows(
            witness.rows, witness.t, witness.k
        )
    except ValueError as exc:
        return f"❌ {exc}", None, refresh_saved_result_choices()

    if not removed_indices:
        return (
            "No directly redundant rows were found. This SCA is row-irredundant.",
            None,
            refresh_saved_result_choices(),
        )

    rows = reduced.rows.tolist()
    fast_result = verify_sca_fast_full(rows, witness.t, witness.k)
    reference_result = ref_verify(rows, witness.t, witness.k)
    if not fast_result.is_valid or not reference_result.is_valid:
        return (
            "❌ Reduced rows failed independent verification; nothing was saved.",
            None,
            refresh_saved_result_choices(),
        )

    optimized = make_witness(
        reduced.rows,
        witness.t,
        witness.k,
        generated_by="scaforge dashboard redundant-row optimizer",
        notes=(
            f"Removed original row indices {removed_indices} from "
            f"SCA({witness.N}; {witness.t}, {witness.k})"
        ),
    )
    output_dir = _PROJECT_ROOT / "witnesses" / "optimized"
    output_path = output_dir / (
        f"SCA_{optimized.N}_{optimized.t}_{optimized.k}_"
        f"{optimized.canonical_hash()[:12]}.json"
    )
    if not output_path.exists():
        optimized.save(str(output_path))

    summary = (
        f"✅ Removed **{len(removed_indices)}** redundant row(s): "
        f"`{removed_indices}`.  \n"
        f"Saved independently verified **SCA({optimized.N}; {optimized.t}, "
        f"{optimized.k})** without modifying the original."
    )
    return summary, str(output_path), refresh_saved_result_choices()


def scan_saved_optimization_opportunities(
) -> Iterator[tuple[str, pd.DataFrame]]:
    """Scan distinct saved witnesses for guaranteed redundant-row removals."""
    from scaforge.witness import Witness

    choices = get_saved_result_choices()
    seen_hashes: set[str] = set()
    opportunities: list[dict] = []
    scanned = 0
    for _, path_string in choices:
        witness = Witness.from_file(path_string)
        witness_hash = witness.canonical_hash()
        if witness_hash in seen_hashes:
            continue
        seen_hashes.add(witness_hash)
        scanned += 1
        try:
            reduced, removed_indices = _remove_redundant_rows(
                witness.rows, witness.t, witness.k
            )
        except ValueError:
            continue
        if removed_indices:
            opportunities.append(
                {
                    "source": Path(path_string).name,
                    "t": witness.t,
                    "k": witness.k,
                    "current N": witness.N,
                    "reduced N": reduced.N,
                    "removable rows": len(removed_indices),
                }
            )
        if scanned % 25 == 0:
            yield (
                f"Scanned {scanned} distinct SCAs; found "
                f"{len(opportunities)} opportunities...",
                pd.DataFrame(opportunities),
            )

    yield (
        f"✅ Scanned {scanned} distinct SCAs and found "
        f"{len(opportunities)} guaranteed optimization opportunities.",
        pd.DataFrame(opportunities),
    )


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

def _plot_bounds(df: pd.DataFrame) -> "matplotlib.figure.Figure":
    """Upper bound + lower bound vs k, one curve per t value."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    if df is None or df.empty:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "Sem dados", ha="center", va="center")
        return fig

    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    t_values = sorted(df["t"].unique())

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.set_xlabel("k  (number of symbols)", fontsize=11)
    ax.set_ylabel("SCAN(t, k)", fontsize=11)
    ax.set_title("Bounds para Sequence Covering Arrays", fontsize=13)
    ax.grid(True, linestyle="--", alpha=0.4)

    legend_handles = []
    for i, t in enumerate(t_values):
        color = palette[i % len(palette)]
        sub = df[df["t"] == t].sort_values("k")
        ks = sub["k"].tolist()

        def _to_num(v: object) -> float:
            try:
                return float(v)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                return float("nan")

        ubs = [_to_num(v) for v in sub["upper_bound"].tolist()]
        lbs = [_to_num(v) for v in sub["lower_bound"].tolist()]

        ax.plot(ks, ubs, "o-", color=color, linewidth=2, label=f"t={t} UB")
        ax.plot(ks, lbs, "s--", color=color, linewidth=1.2, alpha=0.6)
        ax.fill_between(ks, lbs, ubs, alpha=0.12, color=color)
        legend_handles.append(
            mpatches.Patch(color=color, label=f"t = {t}  (——UB  - -LB)")
        )

    ax.legend(handles=legend_handles, fontsize=9)
    fig.tight_layout()
    return fig


def _get_bounds_with_plot() -> "tuple[pd.DataFrame, matplotlib.figure.Figure]":
    df = get_bounds()
    return df, _plot_bounds(df)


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

def _suggest_promising_params() -> tuple[int, int, int, int, str]:
    """Return (t_min, t_max, k_min, k_max, strategy) targeting the pairs with the largest open gaps."""
    from scaforge.bounds import load_bounds
    entries = load_bounds()
    open_gaps = [
        (e.best_upper_bound - e.lower_bound, e.t, e.k)
        for e in entries
        if e.lower_bound is not None and e.best_upper_bound - e.lower_bound > 0
    ]
    if not open_gaps:
        return 3, 4, 5, 10, "priority"
    open_gaps.sort(reverse=True)
    t_vals = [t for _, t, _ in open_gaps]
    k_vals = [k for _, _, k in open_gaps]
    return int(min(t_vals)), int(max(t_vals)), int(min(k_vals)), int(max(k_vals)), "priority"


def run_auto_streaming(
    budget_minutes: float,
    t_min: int, t_max: int,
    k_min: int, k_max: int,
    strategy: str,
    workers: int,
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
            workers=int(workers),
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
            "status": "🔎 Potential improvement" if r.record else ("✅ Valid construction" if r.valid else "⚠️ no result"),
            "runtime_min": f"{r.runtime_seconds/60:.1f}",
        }
        for r in final_results
    ]) if final_results else pd.DataFrame()
    yield "\n".join(log_lines), df


def _bounds_select(evt: gr.SelectData) -> "tuple[str, str]":
    """Return (info markdown, CLI command block) for the clicked bounds row."""
    from scaforge.bounds import load_bounds
    entries = load_bounds()
    row_idx = evt.index[0]
    if row_idx >= len(entries):
        return "_Select a row in the table above._", ""

    e = entries[row_idx]
    lb_str = str(e.lower_bound) if e.lower_bound is not None else "?"
    gap = (e.best_upper_bound - e.lower_bound) if e.lower_bound is not None else None

    if e.status == "exact":
        info = (
            f"### SCA({e.best_upper_bound}; {e.t}, {e.k}) — **exact**\n"
            f"LB = UB = {e.best_upper_bound}.  Bound is proven tight; no search needed."
        )
    else:
        gap_note = f"  |  Gap = **{gap}**" if gap else ""
        info = (
            f"### SCA({e.best_upper_bound}; {e.t}, {e.k})\n"
            f"UB = **{e.best_upper_bound}**  |  LB = {lb_str}{gap_note}  |  status: `{e.status}`\n\n"
            f"Source: {e.source_title or '—'} ({e.source_year or '?'})"
        )

    cli = (
        f"# 1. Build a witness for the current bound\n"
        f"scaforge construct --t {e.t} --k {e.k} --N {e.best_upper_bound} "
        f"--algorithm anneal --budget 60\n\n"
        f"# 2. Try to find a smaller N (improvement campaign)\n"
        f"scaforge campaign --t {e.t} --k {e.k} --start-N {e.best_upper_bound} --budget 300\n\n"
        f"# 3. Verify a saved witness\n"
        f"scaforge verify witnesses/verified/SCA_{{N}}_{e.t}_{e.k}_{{seed}}.json"
    )
    return info, cli


def _leaderboard_select(evt: gr.SelectData) -> "tuple[str, str | None]":
    """Return (detail markdown, witness file path) for the clicked leaderboard row."""
    import json
    from pathlib import Path
    from scaforge.agent.leaderboard import load_leaderboard

    entries = load_leaderboard()
    row_idx = evt.index[0]
    if not entries or row_idx >= len(entries):
        return "_Select a row in the leaderboard above._", None

    e = entries[row_idx]
    status = "✅ Verified" if e.verified else "⚠️ Not verified"
    detail = (
        f"### SCA({e.N}; {e.t}, {e.k})\n"
        f"| Field | Value |\n|---|---|\n"
        f"| t | {e.t} |\n"
        f"| k | {e.k} |\n"
        f"| N | {e.N} |\n"
        f"| Status | {status} |\n"
        f"| Algorithm | `{e.algorithm}` |\n"
        f"| Seed | `{e.seed}` |\n"
        f"| Uncovered | {e.best_uncovered} |\n"
        f"| Date | {e.timestamp_utc[:10] if e.timestamp_utc else '—'} |\n"
    )

    dl_path: str | None = None
    wp = e.witness_path
    if wp:
        p = Path(wp)
        if p.exists():
            dl_path = str(p)
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                meta = data.get("metadata", {})
                rows = data.get("rows", [])
                detail += f"\n**File:** `{p.name}`"
                if rows:
                    detail += f"  ({len(rows)} rows × {len(rows[0])} columns)"
                if meta.get("notes"):
                    detail += f"\n\n**Notes:** {meta['notes']}"
            except Exception:
                pass
        else:
            detail += "\n\n_Witness file not found on disk._"

    return detail, dl_path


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

            # ── Tabela de Bounds ───────────────────────────────────────────
            with gr.Tab("📊 Bounds Table"):
                gr.Markdown(
                    "Known upper bounds for **SCAN(t, k)** — the minimum number of "
                    "permutations needed to cover every ordering of every `t`-subset of `k` symbols.  \n"
                    "**SCAForge** shows the best result found locally; "
                    "**Literature** shows the best published bound."
                )
                with gr.Row():
                    bounds_btn = gr.Button("↺ Refresh", variant="secondary", scale=0)
                    lb_btn2 = gr.Button("↺ Refresh leaderboard", variant="secondary", scale=0)
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("#### Literature & known bounds")
                        gr.Markdown(
                            "<small>Click any row to see construction commands.</small>"
                        )
                        bounds_table = gr.Dataframe(interactive=False)
                    with gr.Column():
                        gr.Markdown("#### Best SCAForge results")
                        gr.Markdown(
                            "<small>Click any row to see details and download the witness.</small>"
                        )
                        lb_table = gr.Dataframe(interactive=False)

                with gr.Row(visible=True):
                    with gr.Column(scale=2):
                        bounds_detail = gr.Markdown(
                            "_Select a row in the bounds table above._"
                        )
                    with gr.Column(scale=2):
                        bounds_cli = gr.Code(
                            label="CLI commands",
                            language="shell",
                            interactive=False,
                        )

                with gr.Row(visible=True):
                    with gr.Column(scale=2):
                        lb_detail = gr.Markdown(
                            "_Select a row in the leaderboard above._"
                        )
                    with gr.Column(scale=1):
                        lb_download = gr.File(
                            label="Download witness",
                            interactive=False,
                            visible=True,
                        )

                bounds_plot = gr.Plot(label="SCAN(t, k) vs k", show_label=False)

                bounds_btn.click(
                    _get_bounds_with_plot,
                    outputs=[bounds_table, bounds_plot],
                )
                lb_btn2.click(get_leaderboard, outputs=lb_table)
                bounds_table.select(_bounds_select, outputs=[bounds_detail, bounds_cli])
                lb_table.select(_leaderboard_select, outputs=[lb_detail, lb_download])
                demo.load(_get_bounds_with_plot, outputs=[bounds_table, bounds_plot])
                demo.load(get_leaderboard, outputs=lb_table)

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
                        c_seed = gr.Number(
                            value=_random_seed(), label="Random seed", precision=0
                        )
                        c_random_seed = gr.Checkbox(
                            value=True,
                            label="Generate a fresh seed for every run",
                        )
                        c_btn = gr.Button("Construct", variant="primary")
                    with gr.Column(scale=3):
                        c_summary = gr.Markdown()
                        c_plot = gr.Plot(label="Analysis plots")
                        c_rows = gr.Dataframe(label="Constructed permutations")

                c_btn.click(
                    _seed_for_run,
                    inputs=[c_seed, c_random_seed],
                    outputs=c_seed,
                ).then(
                    run_construct,
                    inputs=[c_t, c_k, c_N, c_algo, c_budget, c_seed],
                    outputs=[c_summary, c_plot, c_rows],
                )

            # ── Verify ────────────────────────────────────────────────────
            with gr.Tab("🔍 Verify"):
                gr.Markdown(
                    "Choose a saved SCAForge result or upload a witness `.json` file "
                    "to verify correctness and inspect structural statistics."
                )
                with gr.Row():
                    with gr.Column(scale=1, min_width=260):
                        v_result = gr.Dropdown(
                            choices=get_saved_result_choices(),
                            label="Saved SCAForge result",
                            filterable=True,
                        )
                        v_refresh = gr.Button("↺ Refresh results", variant="secondary")
                        v_file = gr.File(
                            label="Or upload witness JSON", file_types=[".json"]
                        )
                        v_ref = gr.Checkbox(
                            label="Use reference verifier (authoritative, slower)"
                        )
                        v_btn = gr.Button("Verify & Analyse", variant="primary")
                        v_optimize_btn = gr.Button(
                            "Remove all redundant rows", variant="secondary"
                        )
                        v_scan_btn = gr.Button(
                            "Scan all saved SCAs for opportunities",
                            variant="secondary",
                        )
                        v_optimize_status = gr.Markdown()
                        v_optimized_file = gr.File(
                            label="Optimized verified witness",
                            interactive=False,
                        )
                    with gr.Column(scale=3):
                        v_summary = gr.Markdown()
                        v_plot = gr.Plot(label="Analysis plots")
                        v_rows = gr.Dataframe(
                            label="Permutation rows — select a row to inspect",
                            interactive=False,
                        )
                        v_row_detail = gr.Markdown(
                            "_Select a permutation row to see its covered t-subsequences._"
                        )
                        v_subsequences = gr.Dataframe(
                            label="Covered ordered t-subsequences",
                            interactive=False,
                        )
                        v_highlighted = gr.HTML()
                        v_scan_status = gr.Markdown()
                        v_scan_results = gr.Dataframe(
                            label="Optimization opportunities",
                            interactive=False,
                        )
                        v_witness_state = gr.State()
                        v_selected_row = gr.State(0)

                    v_refresh.click(refresh_saved_result_choices, outputs=v_result)
                v_btn.click(
                    run_verify,
                    inputs=[v_result, v_file, v_ref],
                    outputs=[v_summary, v_plot, v_rows, v_witness_state],
                )
                v_rows.select(
                    get_row_subsequences,
                    inputs=[v_witness_state],
                    outputs=[
                        v_row_detail,
                        v_subsequences,
                        v_selected_row,
                        v_highlighted,
                    ],
                )
                v_subsequences.select(
                    highlight_row_subsequence,
                    inputs=[v_witness_state, v_selected_row],
                    outputs=v_highlighted,
                )
                v_optimize_btn.click(
                    optimize_verified_witness,
                    inputs=v_witness_state,
                    outputs=[v_optimize_status, v_optimized_file, v_result],
                )
                v_scan_btn.click(
                    scan_saved_optimization_opportunities,
                    outputs=[v_scan_status, v_scan_results],
                )

            # ── Auto Search ───────────────────────────────────────────────
            with gr.Tab("🚀 Auto Search"):
                gr.Markdown(
                    "Set a time budget and let SCAForge automatically schedule and run "
                    "experiments across a grid of `(t, k)` pairs.  \n"
                    "Results are saved and the bounds table is updated after each improvement."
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
                        a_workers = gr.Slider(
                            1,
                            os.cpu_count() or 1,
                            value=os.cpu_count() or 1,
                            step=1,
                            label="CPU workers",
                        )
                        a_seed = gr.Number(
                            value=_random_seed(), label="Random seed", precision=0
                        )
                        a_random_seed = gr.Checkbox(
                            value=True,
                            label="Generate a fresh seed for every run",
                        )
                        a_suggest_btn = gr.Button("🎯 Suggest promising parameters", variant="secondary")
                        a_btn = gr.Button("▶ Start search", variant="primary")
                    with gr.Column(scale=3):
                        a_log = gr.Textbox(
                            label="Progress log",
                            lines=20,
                            interactive=False,
                            autoscroll=True,
                        )
                        a_results = gr.Dataframe(
                            label="Session results",
                            interactive=False,
                        )

                a_btn.click(
                    _seed_for_run,
                    inputs=[a_seed, a_random_seed],
                    outputs=a_seed,
                ).then(
                    run_auto_streaming,
                    inputs=[
                        a_budget, a_t_min, a_t_max, a_k_min, a_k_max,
                        a_strategy, a_workers, a_seed,
                    ],
                    outputs=[a_log, a_results],
                )
                a_suggest_btn.click(
                    _suggest_promising_params,
                    inputs=[],
                    outputs=[a_t_min, a_t_max, a_k_min, a_k_max, a_strategy],
                )

            # ── Advanced ──────────────────────────────────────────────────
            with gr.Tab("⚙️ Advanced"):

                # ── Correctness tests ─────────────────────────────────────
                gr.Markdown("### Correctness tests")
                gr.Markdown(
                    "Runs `pytest tests/` — the full unit test suite.  \n"
                    "All tests must pass before any result can be trusted."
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
                    "Compare algorithms side-by-side on a grid of `(t, k, N)` instances.  \n"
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
                        bm_seed = gr.Number(
                            value=_random_seed(), label="Random seed", precision=0
                        )
                        bm_random_seed = gr.Checkbox(
                            value=True,
                            label="Generate a fresh seed for every run",
                        )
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
                    _seed_for_run,
                    inputs=[bm_seed, bm_random_seed],
                    outputs=bm_seed,
                ).then(
                    run_benchmark,
                    inputs=[bm_t, bm_k_min, bm_k_max, bm_N_mode, bm_N_fixed,
                            bm_algos, bm_budget, bm_seed],
                    outputs=[bm_log, bm_table],
                )

                gr.Markdown("---")

                # ── Sobre ──────────────────────────────────────────────────
                with gr.Accordion("📖 About SCAForge & CLI reference", open=False):
                    gr.Markdown("""
## What is a Sequence Covering Array?

An **`SCA(N; t, k)`** is a set of `N` permutations of `k` symbols such that
every ordering of every `t`-subset of symbols appears as a subsequence
in at least one row.

| Parameter | Meaning |
|-----------|-------------|
| `k` | Number of symbols (events / items) |
| `t` | Strength — every ordering of every `t`-subset must appear |
| `N` | Number of rows (permutations / test cases) |
| `SCAN(t, k)` | Minimum possible `N` — the open research problem |

## CLI reference

```bash
scaforge construct --t 2 --k 5 --N 5 --algorithm anneal --budget 10
scaforge auto --budget 30 --t-min 2 --t-max 3 --k-min 4 --k-max 10
scaforge campaign --t 3 --k 10 --start-N 9 --budget 300
scaforge verify witnesses/verified/example.json --reference
scaforge exact-repair witnesses/verified/example.json --budget 600 --top-k 0
scaforge close-near-miss near_miss.json --output closed.json
```
""")

    return demo


def main() -> None:
    app = build_app()
    app.launch(inbrowser=True, theme=gr.themes.Soft())


if __name__ == "__main__":
    main()
