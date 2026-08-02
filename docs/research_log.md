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
