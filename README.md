# SCAForge

**AI-Guided Search for New Sequence Covering Array Bounds**

SCAForge is a reproducible open-source search engine for constructing
Sequence Covering Arrays (SCAs) and improving published upper bounds for
`SCAN(t, k)`.

## What is a Sequence Covering Array?

An `SCA(N; t, k)` is a set of N permutations of k events such that every
ordering of every t-element subset appears as a subsequence (in relative order)
of at least one permutation.

```
SCAN(t, k) = min { N : SCA(N; t, k) exists }
```

## Quick start

```bash
# Install
pip install -e ".[dev]"

# Run tests
pytest

# Verify a witness
scaforge verify witnesses/verified/example.json

# Construct an SCA
scaforge construct --t 3 --k 10 --N 9 --algorithm anneal --budget 60 -o out.json

# Run a campaign (N-reduction search)
scaforge campaign --t 3 --k 20 --start-N 12 --budget 300

# Show the leaderboard
scaforge leaderboard
```

## Project structure

```
src/scaforge/          Core library
  verifier_reference.py   Immutable reference verifier (mathematical ground truth)
  verifier_fast.py        Fast verifier (must agree with reference)
  coverage.py             Differential evaluation (delta_for_swap)
  interaction_index.py    Combinatorial indexing
  search/                 Search algorithms (greedy, SA, tabu, destroy-repair, …)
  agent/                  Autonomous experiment orchestrator
  analysis/               Structural analysis and plotting

tests/                 Test suite (pytest + Hypothesis)
configs/               YAML experiment configurations
data/bounds.csv        Known bounds database
experiments/           Result logs (append-only JSONL)
witnesses/             Verified and candidate-record witness files
docs/                  Mathematical and technical documentation
```

## Correctness architecture

Two independent verifiers must agree on every result:

1. `verifier_reference.py` — deliberately simple, exhaustive, easy to inspect.
   **Immutable during autonomous experiments.**
2. `verifier_fast.py` — uses compact interaction indices for speed.
   Property-tested against the reference verifier.

A candidate record requires:
1. fast verifier passes
2. reference verifier passes (fresh process)
3. witness hash check
4. schema validation
5. human literature review before claiming "new upper bound"

## Result status vocabulary

| Status | Meaning |
|--------|---------|
| `valid_construction` | verifier confirmed |
| `internal_best` | best found by SCAForge for (t,k) |
| `candidate_record` | smaller than stored bounds.csv value |
| `literature_checked_candidate` | human confirmed no newer result |
| `new_upper_bound` | use only in paper after supervisor review |

## License

MIT
