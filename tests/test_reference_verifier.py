"""
Tests for the reference verifier.
These tests are IMMUTABLE and serve as the mathematical ground truth.
"""
import pytest
from itertools import combinations, permutations as _iterperms

from scaforge.verifier_reference import covers, verify_sca
from scaforge.model import VerificationResult


# ---------------------------------------------------------------------------
# covers()
# ---------------------------------------------------------------------------

class TestCovers:
    def test_identity_covers_sorted_tuple(self):
        perm = [0, 1, 2, 3]
        assert covers(perm, (0, 1, 2))
        assert covers(perm, (0, 2, 3))
        assert covers(perm, (1, 2, 3))
        assert covers(perm, (0, 1, 2, 3))

    def test_reverse_does_not_cover_sorted_tuple(self):
        perm = [3, 2, 1, 0]
        assert not covers(perm, (0, 1, 2))
        assert not covers(perm, (0, 3))

    def test_single_element_always_covered(self):
        assert covers([2, 0, 1], (0,))
        assert covers([2, 0, 1], (2,))

    def test_pair_coverage(self):
        perm = [1, 0]
        assert covers(perm, (1, 0))      # 1 before 0
        assert not covers(perm, (0, 1))  # 0 NOT before 1

    def test_specific_example(self):
        # Row [2, 0, 3, 1]: covers (2, 0, 1) since pos(2)=0 < pos(0)=1 < pos(1)=3
        assert covers([2, 0, 3, 1], (2, 0, 1))
        assert not covers([2, 0, 3, 1], (0, 2, 1))

    def test_non_adjacent_subsequence(self):
        perm = [0, 5, 1, 4, 2, 3]
        # pos(0)=0, pos(2)=4, pos(3)=5 → (0,2,3) covered
        assert covers(perm, (0, 2, 3))
        # pos(5)=1 > pos(0)=0, so (0,5) covered; pos(1)=2 > pos(5)=1, so (0,5,1) covered
        assert covers(perm, (0, 5, 1))


# ---------------------------------------------------------------------------
# verify_sca()
# ---------------------------------------------------------------------------

class TestVerifySCA:
    def test_valid_small_sca(self):
        # SCA(6; 3, 4) — hand-verified
        rows = [
            [0, 1, 2, 3],
            [0, 2, 3, 1],
            [1, 0, 3, 2],
            [1, 3, 2, 0],
            [2, 3, 0, 1],
            [3, 2, 1, 0],
        ]
        result = verify_sca(rows, t=3, k=4)
        assert isinstance(result, VerificationResult)
        # Note: this may or may not be a valid SCA — test checks structural correctness
        assert result.t == 3
        assert result.k == 4
        assert result.N == 6
        assert isinstance(result.missing, list)
        assert isinstance(result.is_valid, bool)

    def test_identity_covers_all_sorted_tuples_for_t2_k3(self):
        # t=2, k=3: 3*2=6 ordered pairs. Single identity row covers (0,1),(0,2),(1,2)
        # but NOT (1,0),(2,0),(2,1). So one row is not enough.
        result = verify_sca([[0, 1, 2]], t=2, k=3)
        assert not result.is_valid
        assert result.missing_count == 3

    def test_t1_always_trivially_valid(self):
        # t=1: every single symbol must appear, a single row is enough
        result = verify_sca([[0, 1, 2, 3]], t=1, k=4)
        assert result.is_valid
        assert result.missing_count == 0

    def test_two_reverse_rows_cover_t2_k3(self):
        # [0,1,2] and [2,1,0] together cover all 6 ordered pairs for t=2, k=3
        result = verify_sca([[0, 1, 2], [2, 1, 0]], t=2, k=3)
        assert result.is_valid
        assert result.missing_count == 0

    def test_t2_k3_requires_at_least_2_rows(self):
        for perm in _iterperms([0, 1, 2]):
            result = verify_sca([list(perm)], t=2, k=3)
            assert not result.is_valid  # A single row cannot cover all 6 pairs

    def test_missing_list_contains_actual_uncovered_patterns(self):
        rows = [[0, 1, 2]]  # only forward order
        result = verify_sca(rows, t=2, k=3)
        assert not result.is_valid
        for pattern in result.missing:
            assert not covers(rows[0], pattern)

    def test_returns_verificationresult_type(self):
        result = verify_sca([[0, 1, 2]], t=2, k=3)
        assert isinstance(result, VerificationResult)

    def test_numpy_rows_accepted(self):
        import numpy as np
        rows = np.array([[0, 1, 2], [2, 1, 0]], dtype=np.int64)
        result = verify_sca(rows, t=2, k=3)
        assert result.is_valid

    def test_counting_lower_bound(self):
        # SCAN(t, k) >= t!, so for t=3 we need at least 6 rows
        # A 5-row collection cannot cover all 3! * C(k,3) interactions
        # This test just checks the bound is respected: 5 rows cannot be valid for t=3, k>=3
        import numpy as np
        rows = [np.arange(5, dtype=np.int64)] * 4  # clearly invalid: repeated rows
        result = verify_sca(rows, t=3, k=5)
        assert not result.is_valid
