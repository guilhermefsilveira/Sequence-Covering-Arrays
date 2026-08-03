# Mathematics

This document is the authoritative mathematical reference for SCAForge.
All claims used in the code are stated and proved here.

---

## Worked Example

Before the formal definitions, here is a concrete `SCA(2; 2, 3)`.

We have `k = 3` symbols `{0, 1, 2}` and strength `t = 2`.
The 6 ordered pairs that must be covered are:
`(0,1)`, `(1,0)`, `(0,2)`, `(2,0)`, `(1,2)`, `(2,1)`.

A pair `(a,b)` is *covered by* a permutation if `a` appears to the left of `b`.

```
Row 0:  0  1  2    covers (0,1), (0,2), (1,2)   ← left-to-right order
Row 1:  2  1  0    covers (2,1), (2,0), (1,0)
```

All 6 pairs appear — so these 2 rows form a valid `SCA(2; 2, 3)`.  
Since 2 rows < 3 symbols, this is also optimal: `SCAN(2, 3) = 2`.

---

## Definitions

### Sequence Covering Array

An **SCA(N; t, k)** is a collection of N permutations of [k] = {0, 1, …, k-1}
such that every ordered t-tuple of distinct symbols appears as a subsequence
(in relative order) in at least one row.

**SCAN(t, k)** = min { N : SCA(N; t, k) exists }

### Coverage

A permutation π covers an ordered tuple (s_1, …, s_t) iff:

    π⁻¹(s₁) < π⁻¹(s₂) < … < π⁻¹(sₜ)

where π⁻¹(s) is the position of symbol s in π.

### Universe size

The number of required ordered interactions is:

    P(k, t) = k! / (k-t)! = C(k,t) · t!

Each individual permutation covers exactly C(k,t) interactions
(one ordered pattern per t-subset).

### Counting lower bound

    SCAN(t, k) ≥ t!

This follows because each row covers exactly C(k,t) interactions, but
the t! orderings of any fixed t-subset must all be covered, and no single
row can cover more than one ordering for any given t-subset.

## Interaction Indexing

    interaction_id = subset_id * t! + pattern_id

**subset_id**: combinatorial number system index for a sorted t-subset (c₀ < c₁ < … < c_{t-1}):

    subset_id = Σᵢ C(cᵢ, i+1)

This is an injective map from sorted t-subsets to [0, C(k,t)).

**pattern_id**: Lehmer (factorial number system) rank of the relative ordering.

Given subset S = (c₀, c₁, …, c_{t-1}), a covered pattern is determined by
sorting S by the symbol positions in the row. The resulting permutation of [0..t-1]
(using rank within S) is then ranked by the Lehmer code.

    pattern_id ∈ [0, t!)

## Symmetry Reductions

### Theorem (global relabelling)

If φ: [k] → [k] is a bijection, then applying φ to every symbol in every
row of an SCA(N; t, k) produces another valid SCA(N; t, k).

**Proof:** Coverage is determined only by relative orderings of symbols.
A global bijection preserves relative orderings. □

**Consequence (implemented in analysis/symmetry.py):** WLOG, fix the first
row to the identity permutation (0, 1, 2, …, k-1). This reduces the search
space by a factor of k!.

No other symmetry reduction is applied in the search without a proof in this file.
