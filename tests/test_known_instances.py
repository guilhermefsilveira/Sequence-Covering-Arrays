"""
Regression tests for known SCA instances.

Every confirmed witness becomes a permanent regression fixture.
Sources:
  - SCA(2; 2, 3): minimal example — identity + reverse
  - SCA(2; 2, 4): identity + reverse covers all 12 ordered pairs
  - SCA(6; 3, 3): all 6 permutations of {0,1,2} cover all 3!=6 triples
  - SCA(1; 1, 4): any single permutation covers all 1-tuples
"""
import numpy as np
import pytest
from itertools import permutations as _iterperms

from scaforge.verifier_reference import verify_sca as ref_verify
from scaforge.verifier_fast import verify_sca_fast


# Each entry: (rows, t, k, description)
KNOWN_VALID_INSTANCES = [
    (
        # SCA(2; 2, 3): identity + reverse covers all 3*2=6 ordered pairs
        [[0, 1, 2], [2, 1, 0]],
        2, 3,
        "SCA(2; 2, 3)",
    ),
    (
        # SCA(2; 2, 4): identity + reverse covers all 4*3=12 ordered pairs
        [[0, 1, 2, 3], [3, 2, 1, 0]],
        2, 4,
        "SCA(2; 2, 4)",
    ),
    (
        # t=1, k=4: any single permutation suffices
        [[0, 1, 2, 3]],
        1, 4,
        "SCA(1; 1, 4)",
    ),
    (
        # SCA(6; 3, 3): all 6 permutations of {0,1,2} cover all 3!=6 triples
        list(_iterperms([0, 1, 2])),
        3, 3,
        "SCA(6; 3, 3)",
    ),
]

KNOWN_INVALID_INSTANCES = [
    # A single row cannot cover all 3!=6 orderings for t=3
    ([[0, 1, 2, 3]], 3, 4, "single row t=3 k=4"),
    # Five rows with same pattern: misses many interactions
    ([[0, 1, 2]] * 5, 2, 3, "five identical rows t=2 k=3"),
]


@pytest.mark.parametrize("rows,t,k,desc", KNOWN_VALID_INSTANCES)
def test_known_valid_reference(rows, t, k, desc):
    result = ref_verify(rows, t=t, k=k)
    assert result.is_valid, (
        f"{desc}: reference verifier says INVALID "
        f"(missing {result.missing_count} interactions)\n"
        f"First few missing: {result.missing[:5]}"
    )


@pytest.mark.parametrize("rows,t,k,desc", KNOWN_VALID_INSTANCES)
def test_known_valid_fast(rows, t, k, desc):
    result = verify_sca_fast(rows, t=t, k=k)
    assert result.is_valid, (
        f"{desc}: fast verifier says INVALID (missing {result.missing_count})"
    )


@pytest.mark.parametrize("rows,t,k,desc", KNOWN_INVALID_INSTANCES)
def test_known_invalid_reference(rows, t, k, desc):
    result = ref_verify(rows, t=t, k=k)
    assert not result.is_valid, f"{desc}: expected INVALID but got VALID"


@pytest.mark.parametrize("rows,t,k,desc", KNOWN_INVALID_INSTANCES)
def test_known_invalid_fast(rows, t, k, desc):
    result = verify_sca_fast(rows, t=t, k=k)
    assert not result.is_valid, f"{desc}: expected INVALID but got VALID"


class TestInteractionCounts:
    def test_universe_size_t2_k4(self):
        from scaforge.interaction_index import universe_size
        from math import comb, factorial
        assert universe_size(4, 2) == comb(4, 2) * factorial(2)  # 6*2=12

    def test_universe_size_t3_k4(self):
        from scaforge.interaction_index import universe_size
        from math import comb, factorial
        assert universe_size(4, 3) == comb(4, 3) * factorial(3)  # 4*6=24

    def test_single_row_covers_exactly_C_k_t_interactions(self):
        from scaforge.interaction_index import row_covered_interactions
        from math import comb
        row = np.array([0, 1, 2, 3], dtype=np.int64)
        iids = row_covered_interactions(row, k=4, t=3)
        assert len(iids) == comb(4, 3)  # 4
        assert len(set(iids.tolist())) == comb(4, 3)  # all distinct

    def test_subset_id_is_injective_for_t2_k5(self):
        from scaforge.interaction_index import subset_id, all_subsets
        subsets = all_subsets(5, 2)
        ids = [subset_id(s) for s in subsets]
        assert len(ids) == len(set(ids)), "subset_id must be injective"

    def test_lehmer_rank_is_bijection_for_t3(self):
        from scaforge.interaction_index import lehmer_rank
        from itertools import permutations
        perms = list(permutations(range(3)))
        ranks = [lehmer_rank(p) for p in perms]
        assert sorted(ranks) == list(range(6)), "Lehmer rank must be a bijection onto [0,6)"
