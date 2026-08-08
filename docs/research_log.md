# Research Log

Record each autonomous experiment here. Format:

---

## YYYY-MM-DD — Description

**Hypothesis:** …

**Benchmark:** …

**Result:** …

**Decision:** Keep / Revert

---

## 2026-08-02 — Project initialisation

**Hypothesis:** The SCAForge engine can reproduce known small instances and pass
all correctness tests before any frontier search begins.

**Benchmark:** test_known_instances.py + test_reference_verifier.py

**Result:** All tests pass. Greedy constructor reproduces SCA(2;2,3) and SCA(1;1,4).

**Decision:** Keep (Milestone 0–1 complete)

---

## 2026-08-07 — Process-level parallel search

**Hypothesis:** Independent seeded construction and repair attempts in separate
processes will use multiple CPU cores and return the best completed attempt.

**Benchmark:** t=3, k=8, N=18, seed=42, 2-second repair budget; one worker
versus two workers with seeds 42 and 1042 on Windows ARM64.

**Result:** Both configurations found a valid result with best_uncovered=0 and
best_singletons=27. The tiny benchmark took 0.049s serial and 0.513s parallel,
where Windows process startup dominated because the search finished early.

**Decision:** Keep. This enables CPU parallelism for meaningful long-running
campaigns without changing verifier behavior.
