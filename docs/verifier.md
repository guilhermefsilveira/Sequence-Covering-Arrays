# Verifier Documentation

## Reference verifier (`verifier_reference.py`)

Simple, exhaustive, correct. **Immutable during autonomous experiments.**

Algorithm:
1. Enumerate all C(k,t) t-subsets of [k]
2. For each subset, enumerate all t! orderings
3. For each ordered tuple, check if any row covers it
4. Return the full list of uncovered interactions

Time complexity: O(N · C(k,t) · t! · t)

## Fast verifier (`verifier_fast.py`)

Uses compact interaction indices. Agrees bit-for-bit with the reference verifier.

Algorithm:
1. For each row, compute its covered interaction_ids via `row_covered_interactions`
2. Increment `coverage_count[iid]` for each covered interaction
3. Count interactions with `coverage_count == 0`

Time complexity: O(N · C(k,t) · t log t)

## Independent verification rule

Every candidate mathematical result must pass:
1. Fast verifier
2. Reference verifier in a fresh subprocess
3. Witness file SHA-256 hash check
4. Schema validation
5. (For publishable results) Third independent verifier

## Differential verifier (coverage.py)

Used during search for O(C(k-1,t-1)) per move rather than O(C(k,t)).

See `delta_for_swap`, `apply_swap`, `rollback_swap`.

Property-tested against full recomputation using Hypothesis (test_differential_updates.py).
