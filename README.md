# SCAForge

**AI-Guided Search for New Sequence Covering Array Bounds**

SCAForge is a reproducible open-source tool for constructing **Sequence
Covering Arrays (SCAs)** and improving published upper bounds for `SCAN(t, k)`.
It combines greedy construction, simulated annealing, and a self-scheduling
experiment runner, with a web dashboard and full correctness verification.

**Project website:** [SCAForge Bounds and Leaderboard](https://guilhermefsilveira.github.io/Sequence-Covering-Arrays/)

---

## What is a Sequence Covering Array?

Imagine you are testing software that reacts to events — such as button presses,
network packets, or sensor readings. Each event can happen in many orders. A
**Sequence Covering Array** is the *smallest* set of test cases (permutations)
that guarantees every possible ordering of every small group of `t` events
appears at least once.

More precisely, an **`SCA(N; t, k)`** is a set of `N` permutations of
`k` symbols `{0, 1, …, k-1}` such that every ordered `t`-tuple of distinct
symbols appears as a subsequence in at least one permutation.

**Notation:**
- `k` — number of symbols (events / items)
- `t` — strength (how many you want every ordering of)
- `N` — number of rows (test cases / permutations)
- `SCAN(t, k)` — the *minimum* possible N; finding this is the hard open problem

```
SCAN(t, k) = min { N : SCA(N; t, k) exists }
```

### Concrete example: SCA(2; 2, 3)

With `k = 3` symbols and strength `t = 2`, there are `3 × 2 = 6` ordered pairs
to cover: `(0,1)`, `(1,0)`, `(0,2)`, `(2,0)`, `(1,2)`, `(2,1)`.

Two rows are enough:
```
Row 0:  0  1  2    covers (0,1), (0,2), (1,2)
Row 1:  2  1  0    covers (2,1), (2,0), (1,0)
```
All 6 ordered pairs appear as subsequences, so this is a valid `SCA(2; 2, 3)`
and `SCAN(2, 3) = 2`.

---

## Quick start

```bash
# Install
pip install -e ".[dev]"

# Run all tests
pytest

# Launch the web dashboard (easiest way to explore)
scaforge dashboard

# Construct an SCA manually
scaforge construct --t 2 --k 5 --N 5 --algorithm anneal --budget 10

# Let the auto-scheduler fill a time budget automatically
scaforge auto --budget 30 --t-min 2 --t-max 3 --k-min 4 --k-max 10

# Run a targeted campaign to try to reduce N
scaforge campaign --t 3 --k 10 --start-N 9 --budget 300

# Verify a saved witness file
scaforge verify witnesses/verified/example.json --reference

# Show all best results found so far
scaforge leaderboard
```

---

## How the search works

```
  1. GREEDY INIT    — build N rows, each time picking the permutation
                      that covers the most still-uncovered interactions

  2. SIMULATED      — swap two positions in one row at a time; accept
     ANNEALING         improvements (and occasionally bad moves to escape
                      local optima); uses differential evaluation for speed

  3. DESTROY &      — delete the least-useful row; repair the remaining
     REPAIR           N-1 rows with SA; if valid, we've improved SCAN(t,k)!

  4. VERIFY         — two independent verifiers must both confirm the result

  5. SAVE WITNESS   — store the proven construction as a canonical,
                      SHA-256-hashed JSON witness file
```

The **auto mode** wraps this loop across a whole grid of `(t, k)` pairs and
allocates your time budget intelligently.

---

## Project structure

```
src/scaforge/
  model.py                Core data structures (SCAState, SwapDelta)
  interaction_index.py    Combinatorial math: subset IDs, Lehmer ranks
  coverage.py             Coverage counters + fast differential evaluation
  verifier_reference.py   Simple ground-truth verifier  ← IMMUTABLE
  verifier_fast.py        Fast verifier using interaction indices
  witness.py              Canonical JSON format + SHA-256 hash
  bounds.py               Known bounds database (data/bounds.csv)
  dashboard.py            Gradio web UI
  search/
    greedy.py             Greedy row-by-row constructor
    simulated_annealing.py  SA with reheating and differential moves
    destroy_repair.py     N → N-1 reduction via row deletion + SA repair
    tabu.py               Tabu search with short-term memory
    portfolio.py          Parallel multi-start SA
    evolutionary.py       Population-based recombination
  agent/
    orchestrator.py       Single (t,k) campaign loop
    auto_scheduler.py     Time-budget scheduler across (t,k) grids
    leaderboard.py        Track best results per (t,k)
    experiment_schema.py  Pydantic result schema
  analysis/
    structure.py          Coverage histogram, Kendall tau, per-row stats
    symmetry.py           Symmetry reductions (WLOG canonicalisation)
    plots.py              matplotlib charts

tests/                    pytest + Hypothesis property tests
configs/                  YAML experiment configs
data/bounds.csv           Best known upper bounds per (t,k)
experiments/              Append-only result logs (JSONL)
witnesses/                Verified and candidate-record JSON witness files
docs/                     Mathematical and technical documentation
```

---

## Correctness architecture

Every claimed result passes through five independent checks:

1. **Fast verifier** (`verifier_fast.py`) — interaction-index based, O(N·C(k,t))
2. **Reference verifier** (`verifier_reference.py`) — naive exhaustive check,
   deliberately simple and easy to inspect; **never modified during experiments**
3. **Witness hash** — SHA-256 of canonical JSON ensures the file is unchanged
4. **Schema validation** — checks row length and permutation validity
5. **Human review** — required before publishing as a new upper bound

---

## Result status vocabulary

| Status | Meaning |
|--------|---------|
| `verified_construction` | Both verifiers confirmed |
| `internal_best` | Best N found by SCAForge; not yet compared to literature |
| `literature_checked_candidate` | Human confirmed no newer published result |
| `new_upper_bound` | Use only in a paper, after supervisor review |
| `known` | Exact value or bound verified against published literature |

---

## Key parameters explained

| Parameter | Meaning | Typical range |
|-----------|---------|---------------|
| `t` | Strength — how many events you cover all orderings of | 2–4 |
| `k` | Number of symbols / events | 3–20+ |
| `N` | Number of rows (permutations) in the array | t! – hundreds |
| `--budget` | Search time in seconds (per N-value for campaign) | 30–3600 |
| `--budget` (auto) | Total session time in **minutes** | 5–480 |

---

## License

MIT
