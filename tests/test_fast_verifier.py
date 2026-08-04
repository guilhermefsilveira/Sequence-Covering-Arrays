"""
Tests that the fast verifier agrees with the reference verifier.
Uses Hypothesis for property-based testing.
"""
import pytest
import numpy as np
from itertools import permutations as _iterperms

from hypothesis import given, settings, assume
from hypothesis import strategies as st

from scaforge.verifier_reference import verify_sca as ref_verify
from scaforge.verifier_fast import verify_sca_fast, verify_sca_fast_full
from scaforge.interaction_index import universe_size, all_subsets


# ---------------------------------------------------------------------------
# Deterministic agreement tests
# ---------------------------------------------------------------------------

class TestFastVerifierAgreement:
    def test_single_row_t2_k3(self):
        for perm in _iterperms([0, 1, 2]):
            rows = [list(perm)]
            ref = ref_verify(rows, t=2, k=3)
            fast = verify_sca_fast(rows, t=2, k=3)
            assert fast.is_valid == ref.is_valid
            assert fast.missing_count == ref.missing_count

    def test_two_rows_t2_k3(self):
        rows = [[0, 1, 2], [2, 1, 0]]
        ref = ref_verify(rows, t=2, k=3)
        fast = verify_sca_fast(rows, t=2, k=3)
        assert fast.is_valid == ref.is_valid

    def test_valid_t3_k4_example(self):
        # A known valid SCA(6; 3, 4)
        rows = [
            [0, 1, 2, 3], [3, 2, 1, 0],
            [0, 2, 3, 1], [1, 3, 2, 0],
            [1, 0, 3, 2], [2, 3, 0, 1],
        ]
        # First check reference; then verify fast agrees
        ref = ref_verify(rows, t=3, k=4)
        fast = verify_sca_fast(rows, t=3, k=4)
        assert fast.is_valid == ref.is_valid
        assert fast.missing_count == ref.missing_count

    def test_fast_full_matches_reference_missing_list(self):
        rows = [[0, 1, 2], [1, 0, 2]]
        ref = ref_verify(rows, t=2, k=3)
        fast_full = verify_sca_fast_full(rows, t=2, k=3)
        assert fast_full.is_valid == ref.is_valid
        assert fast_full.missing_count == ref.missing_count
        # Missing sets must match (order may differ)
        assert set(fast_full.missing) == set(ref.missing)


# ---------------------------------------------------------------------------
# Property-based tests
# ---------------------------------------------------------------------------

def _random_rows(draw, t: int, k: int, max_N: int = 8) -> list[list[int]]:
    N = draw(st.integers(1, max_N))
    rows = []
    for _ in range(N):
        perm = list(range(k))
        perm = draw(st.permutations(perm))
        rows.append(perm)
    return rows


@settings(max_examples=200, deadline=None)
@given(
    t=st.integers(2, 3),
    k=st.integers(3, 6),
    data=st.data(),
)
def test_fast_agrees_with_reference(t: int, k: int, data) -> None:
    assume(k >= t)
    N = data.draw(st.integers(1, 6))
    rows = [data.draw(st.permutations(list(range(k)))) for _ in range(N)]
    rows = [list(r) for r in rows]

    ref = ref_verify(rows, t=t, k=k)
    fast = verify_sca_fast(rows, t=t, k=k)

    assert fast.is_valid == ref.is_valid, (
        f"Disagreement for t={t}, k={k}, N={N}\n"
        f"rows={rows}\n"
        f"ref.is_valid={ref.is_valid}, fast.is_valid={fast.is_valid}\n"
        f"ref.missing_count={ref.missing_count}, fast.missing_count={fast.missing_count}"
    )
    assert fast.missing_count == ref.missing_count


@settings(max_examples=60, deadline=None)
@given(
    t=st.just(4),
    k=st.integers(4, 6),
    data=st.data(),
)
def test_fast_agrees_with_reference_t4(t: int, k: int, data) -> None:
    """Verifier agreement for t=4 — critical for the (4,6+) frontier."""
    N = data.draw(st.integers(1, 5))
    rows = [data.draw(st.permutations(list(range(k)))) for _ in range(N)]
    rows = [list(r) for r in rows]

    ref = ref_verify(rows, t=t, k=k)
    fast = verify_sca_fast(rows, t=t, k=k)

    assert fast.is_valid == ref.is_valid, (
        f"Disagreement for t={t}, k={k}, N={N}\n"
        f"rows={rows}\n"
        f"ref.is_valid={ref.is_valid}, fast.is_valid={fast.is_valid}\n"
        f"ref.missing_count={ref.missing_count}, fast.missing_count={fast.missing_count}"
    )
    assert fast.missing_count == ref.missing_count


@settings(max_examples=100, deadline=None)
@given(
    t=st.integers(2, 3),
    k=st.integers(3, 5),
    data=st.data(),
)
def test_fast_full_missing_set_matches_reference(t: int, k: int, data) -> None:
    assume(k >= t)
    N = data.draw(st.integers(1, 5))
    rows = [list(data.draw(st.permutations(list(range(k))))) for _ in range(N)]

    ref = ref_verify(rows, t=t, k=k)
    fast_full = verify_sca_fast_full(rows, t=t, k=k)

    assert set(fast_full.missing) == set(ref.missing), (
        f"t={t}, k={k}, N={N}, rows={rows}\n"
        f"ref.missing={ref.missing}\n"
        f"fast.missing={fast_full.missing}"
    )
