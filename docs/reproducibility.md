# Reproducibility Requirements

Every published result must include all of the following.

## Required fields

| Field | Source |
|-------|--------|
| Complete witness JSON | `witnesses/` directory |
| Verifier source | `src/scaforge/verifier_reference.py` |
| Exact git commit | `git rev-parse HEAD` |
| Command used | CLI invocation |
| Random seed(s) | `--seed` parameter |
| Configuration file | `configs/` YAML |
| Machine / CPU | `experiments/results.jsonl` |
| Runtime | `experiments/results.jsonl` |
| SHA-256 of witness | `witness.canonical_hash()` |
| Independent verification log | separate run of reference verifier |

## Witness hash

Computed over canonical content only (rows after relabelling, sorted),
excluding mutable commentary fields. This allows comparing witnesses across
different metadata.

## Stochastic search reproducibility

If stochastic search finds a record once, the witness itself is sufficient
to prove existence. The search method's reproducibility is still important
for academic credibility.

To reproduce a result:
```bash
scaforge construct --t T --k K --N N --algorithm anneal \
    --budget SECONDS --seed SEED -o witness.json
scaforge verify witness.json --reference
```
