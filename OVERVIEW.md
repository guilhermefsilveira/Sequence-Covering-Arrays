# SCAForge — Project Overview

## The Problem

A **Sequence Covering Array (SCA)** is a set of permutations that together "cover" every possible ordering of every small group of symbols.

More precisely, an **SCA(N; t, k)** is a collection of N permutations of k symbols `{0, 1, …, k-1}` such that every ordered t-tuple of distinct symbols appears as a **subsequence** in at least one of the N permutations.

The central open problem is finding the **minimum** N for each pair (t, k):

```
SCAN(t, k) = min { N : SCA(N; t, k) exists }
```

This minimum is called the **sequence covering array number**. For most (t, k) pairs, the exact value is unknown — only upper and lower bounds exist.

### Why does it matter?

SCAs have direct applications in **software testing**. If you have k events that can occur in any order (API calls, UI interactions, sensor signals), an SCA guarantees that your test suite exercises every possible ordering of every group of t events — with the fewest possible test cases. Smaller SCAN(t, k) means cheaper, faster test suites.

### Concrete example

With k = 3 symbols and strength t = 2, there are 3 × 2 = 6 ordered pairs to cover.
Two rows suffice:

```
Row 0:  0  1  2    ← covers (0,1), (0,2), (1,2)
Row 1:  2  1  0    ← covers (2,1), (2,0), (1,0)
```

All 6 ordered pairs appear as subsequences, so SCAN(2, 3) = 2.

---

## What SCAForge Does

SCAForge is an open-source Python tool that **constructs SCAs and searches for smaller ones**, aiming to improve the best known upper bounds for SCAN(t, k).

### Search pipeline

```
1. GREEDY INIT     Build N rows greedily — each new row covers as many
                   still-uncovered t-tuples as possible.

2. SIMULATED       Swap pairs of symbols within rows; accept improvements
   ANNEALING       always and bad moves occasionally (to escape local optima).
                   Uses differential evaluation for speed.

3. DESTROY &       Delete the least-useful row (N → N-1). Repair with SA.
   REPAIR          If a valid SCA(N-1; t, k) is found, we've improved the bound!

4. VERIFY          Two independent verifiers must both confirm the result.

5. SAVE WITNESS    Store the proven construction as a canonical,
                   SHA-256-hashed JSON witness file.
```

The **auto mode** wraps this loop across a whole grid of (t, k) pairs and allocates a total time budget intelligently across candidates most likely to improve.

### Other algorithms implemented

| Algorithm | Description |
|-----------|-------------|
| Greedy | Fast construction, good starting point |
| Simulated Annealing | Primary search engine |
| Tabu Search | Short-term memory to avoid revisiting states |
| Portfolio | Parallel multi-start SA |
| Evolutionary | Population-based recombination |

### Correctness guarantees

Every result passes five independent checks before being recorded:

1. **Fast verifier** — interaction-index based, checks all C(k, t) · t! tuples
2. **Reference verifier** — deliberately simple naive check (this file is never modified during experiments)
3. **Witness hash** — SHA-256 of canonical JSON confirms the file is unchanged
4. **Schema validation** — checks row length and permutation validity
5. **Human review** — required before publishing as a new upper bound

---

## What Has Been Found

The table below shows the current state of known bounds. Entries are sourced from published literature, mathematical proofs, or SCAForge computations (marked as *candidate records*).

### Strength t = 2

For t = 2, the answer is trivially known for all k: the identity permutation and its reverse together cover all ordered pairs. So **SCAN(2, k) = 2** for all k ≥ 2.

### Strength t = 3

| k | Best Upper Bound (N ≤) | Lower Bound (N ≥) | Gap | Status | Source |
|---|------------------------|-------------------|-----|--------|--------|
| 3 | **6** | 6 | 0 | Exact | Levenshtein 1991 |
| 4 | **6** | 6 | 0 | Exact | Levenshtein 1991 |
| 5 | **7** | 7 | 0 | **Exact** | Chee et al. 2013 |
| 6 | **8** | 7 | 1 | Internal best | SCAForge 2026 |
| 7 | **8** | 7 | 1 | Internal best | SCAForge 2026 |
| 8 | **9** | 7 | 2 | Internal best | SCAForge 2026 |
| 9 | **9** | 7 | 2 | Known upper bound | Torres-Jimenez 2022* |
| 10 | **9** | 7 | 2 | Known upper bound | Torres-Jimenez 2022 |

\* Derived by subarray restriction: any SCA(9; 3, 10) contains a sub-array that is a valid SCA(9; 3, 9).

**Key theorem (Levenshtein 1991):** SCAN(t, t) = SCAN(t, t+1) = t! exactly. This gives the exact values for k = 3 and k = 4 above.

**SCAN(3, 5) = 7 exactly** (Chee et al. 2013): a 7-row construction is known, and 6 rows are provably insufficient by permutation-shattering arguments. SCAForge independently rediscovered this optimum, which validates the search engine.

### Strength t = 4

| k | Best Upper Bound (N ≤) | Lower Bound (N ≥) | Gap | Status | Source |
|---|------------------------|-------------------|-----|--------|--------|
| 4 | **24** | 24 | 0 | Exact | Levenshtein 1991 |
| 5 | **24** | 24 | 0 | Exact | Levenshtein 1991 |
| 6 | **24** | 24 | 0 | **Exact** | Gentle-Horsley-Wanless 2025 |
| 7 | **38** | 26 | 12 | Internal best | SCAForge 2026 / Gentle-Horsley-Wanless 2025 |
| 8 | **43** | 26 | 17 | Internal best | SCAForge 2026 |
| 9 | **47** | 26 | 21 | Known upper bound | Torres-Jimenez 2022* |
| 10 | **47** | 26 | 21 | Known upper bound | Torres-Jimenez 2022 |

\* Same subarray restriction argument as t = 3.

**SCAN(4, 6) = 24 exactly** (Mathon-Tran van Trung; confirmed by Gentle-Horsley-Wanless 2025): the Mathon-Tran van Trung construction achieves the trivial lower bound of 4! = 24. This is the sole known case where SCAN(t, k) = t! for k > t+1, an exception that Levenshtein's original conjecture did not anticipate.

The lower bound **26** for (t=4, k=7) and all k ≥ 7 comes from Gentle, Horsley & Wanless (2025), published in *Designs, Codes and Cryptography*.

### Summary of open gaps

The most interesting open problems (large gap, small enough to be tractable) are:

| (t, k) | Gap (UB − LB) | Why it matters |
|--------|--------------|----------------|
| (4, 7) | 12 | Tightest non-trivial lower bound available (LB=26) |
| (4, 8) | 17 | Large room for improvement |
| (3, 6) | 1 | Tiny gap; finding N=7 would close it |
| (3, 8) | 2 | Small gap, plausible to close |

---

## Literature Referenced

| Reference | Key contribution |
|-----------|-----------------|
| Levenshtein, V.I. (1991). *Perfect codes in the metric of deletions and insertions.* | Proved SCAN(t, t) = SCAN(t, t+1) = t! exactly |
| Chee, Y.M. et al. (2013). *Covering and packing for sequences.* | SCAN(3,5)=7 exact; SCAForge independently rediscovered this |
| Torres-Jimenez, J. et al. (2022). *New upper bounds for sequence covering arrays using a 3-stage approach.* Expert Systems with Applications. [DOI: 10.1016/j.eswa.2022.118022](https://doi.org/10.1016/j.eswa.2022.118022) | Best known upper bounds for t=3,4, k up to 10 |
| Gentle, A., Horsley, D. & Wanless, I. (2025). *Excess coverage arrays and Levenshtein's conjecture.* Designs, Codes and Cryptography 93, 5257–5269. [DOI: 10.1007/s10623-025-01722-9](https://doi.org/10.1007/s10623-025-01722-9) | SCAN(4,6)=24 exact; LB=26 for SCAN(4,k) all k≥7 |

---

## How to Use SCAForge

```bash
# Install
pip install -e ".[dev]"

# Web dashboard (easiest)
scaforge dashboard

# Construct a specific SCA
scaforge construct --t 3 --k 8 --N 9 --algorithm anneal --budget 60

# Run a targeted campaign to try to reduce N below current best
scaforge campaign --t 4 --k 7 --start-N 38 --budget 300

# Let the auto-scheduler explore a grid with a time budget (minutes)
scaforge auto --budget 60 --t-min 3 --t-max 4 --k-min 5 --k-max 10

# Verify a witness file
scaforge verify witnesses/verified/example.json --reference

# Show all best results
scaforge leaderboard
```

---

## Repository

**GitHub:** https://github.com/guilhermefsilveira/Sequence-Covering-Arrays

**License:** MIT
