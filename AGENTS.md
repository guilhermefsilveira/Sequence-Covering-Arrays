You are working on a computational mathematics research project.

Primary objective:
Find smaller valid Sequence Covering Arrays and improve published upper bounds for SCAN(t, k).

Correctness hierarchy:
1. Mathematical definition (docs/mathematics.md)
2. Reference verifier (src/scaforge/verifier_reference.py)
3. Tests (tests/)
4. Search performance

Never weaken verification in order to improve a score.

Before changing a search algorithm:
- state one explicit hypothesis
- identify the benchmark (instances, seeds, budget)
- define the success metric (primary: best_uncovered, secondary: success_rate, area_under_curve)

After changing it:
- run: pytest
- run the same fixed benchmark as the baseline
- record the result even if worse
- revert changes that do not improve the intended metric unless they improve clarity or correctness

Files treated as IMMUTABLE during autonomous experiments:
- src/scaforge/verifier_reference.py
- tests/test_reference_verifier.py
- data/bounds.csv

Agent-editable scope:
- src/scaforge/search/**
- configs/**
- src/scaforge/agent/**
- native/optional_fast_backend/**

A solution is mathematically interesting only when the independent reference verifier passes.

Never call a result a "new record" automatically.
Use "candidate_record" until a human performs a current literature search.

Prefer simple measurable modifications over large rewrites.
Preserve experiment history (append to experiments/results.jsonl, never overwrite).
Commit logically with descriptive messages.

Experiment loop:
1. Read experiments/leaderboard.csv and docs/research_log.md (last 20 entries)
2. Form one explicit hypothesis
3. Modify one search component
4. Run: pytest
5. Run benchmark with fixed budget
6. Record metrics
7. Compare against baseline
8. Keep or revert the change
9. Write a short entry to docs/research_log.md
