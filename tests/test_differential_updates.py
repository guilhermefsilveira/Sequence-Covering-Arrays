"""
Property-based tests for differential evaluation.

Core invariant: apply(delta) then full_recompute must give the same state.
And: rollback(delta) must exactly restore the original state.
"""
import numpy as np
import pytest
from hypothesis import given, settings, assume
from hypothesis import strategies as st
from itertools import permutations as _iterperms

from scaforge.coverage import (
    full_recompute, delta_for_swap, apply_swap, rollback_swap, copy_state,
)
from scaforge.model import SCAState


def _random_state(draw, t: int, k: int, N: int) -> SCAState:
    rows = []
    for _ in range(N):
        perm = list(range(k))
        perm = list(draw(st.permutations(perm)))
        rows.append(perm)
    return full_recompute(np.array(rows, dtype=np.int64), t, k)


# ---------------------------------------------------------------------------
# Deterministic tests
# ---------------------------------------------------------------------------

class TestDifferentialEvaluation:
    def test_null_swap_zero_delta(self):
        rows = np.array([[0, 1, 2, 3], [3, 2, 1, 0]], dtype=np.int64)
        state = full_recompute(rows, t=2, k=4)
        delta = delta_for_swap(state, 0, 1, 1)  # same position
        assert delta.delta_uncovered == 0
        assert delta.delta_singletons == 0
        assert delta.changes == []

    def test_apply_then_recompute_agrees(self):
        rows = np.array([[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1]], dtype=np.int64)
        state = full_recompute(rows, t=3, k=4)
        original = copy_state(state)

        delta = delta_for_swap(state, 0, 0, 2)
        apply_swap(state, 0, 0, 2, delta)

        # Full recompute of new rows
        recomputed = full_recompute(state.rows, state.t, state.k)

        assert state.uncovered_count == recomputed.uncovered_count, (
            f"uncovered: delta={state.uncovered_count}, recompute={recomputed.uncovered_count}"
        )
        assert state.singleton_count == recomputed.singleton_count
        np.testing.assert_array_equal(state.coverage_count, recomputed.coverage_count)

    def test_rollback_restores_state(self):
        rows = np.array([[0, 1, 2, 3], [1, 0, 3, 2]], dtype=np.int64)
        state = full_recompute(rows, t=2, k=4)
        original = copy_state(state)

        delta = delta_for_swap(state, 0, 0, 3)
        apply_swap(state, 0, 0, 3, delta)
        rollback_swap(state, 0, 0, 3, delta)

        np.testing.assert_array_equal(state.rows, original.rows)
        np.testing.assert_array_equal(state.coverage_count, original.coverage_count)
        assert state.uncovered_count == original.uncovered_count
        assert state.singleton_count == original.singleton_count

    def test_delta_uncovered_tracks_recompute(self):
        rows = np.array([[0, 1, 2, 3], [3, 2, 1, 0]], dtype=np.int64)
        state = full_recompute(rows, t=3, k=4)

        for row_id in range(2):
            for pos_i in range(4):
                for pos_j in range(4):
                    if pos_i == pos_j:
                        continue
                    state_copy = copy_state(state)
                    delta = delta_for_swap(state_copy, row_id, pos_i, pos_j)
                    apply_swap(state_copy, row_id, pos_i, pos_j, delta)
                    recomputed = full_recompute(state_copy.rows, state.t, state.k)
                    assert state_copy.uncovered_count == recomputed.uncovered_count
                    assert state_copy.singleton_count == recomputed.singleton_count


# ---------------------------------------------------------------------------
# Property-based tests
# ---------------------------------------------------------------------------

@settings(max_examples=300, deadline=None)
@given(
    t=st.integers(2, 3),
    k=st.integers(3, 6),
    data=st.data(),
)
def test_apply_delta_equals_full_recompute(t: int, k: int, data) -> None:
    assume(k >= t)
    N = data.draw(st.integers(2, 5))
    rows = [list(data.draw(st.permutations(list(range(k))))) for _ in range(N)]
    state = full_recompute(np.array(rows, dtype=np.int64), t, k)

    row_id = data.draw(st.integers(0, N - 1))
    pos_i = data.draw(st.integers(0, k - 1))
    pos_j = data.draw(st.integers(0, k - 2))
    if pos_j >= pos_i:
        pos_j += 1

    delta = delta_for_swap(state, row_id, pos_i, pos_j)
    apply_swap(state, row_id, pos_i, pos_j, delta)
    recomputed = full_recompute(state.rows, t, k)

    assert state.uncovered_count == recomputed.uncovered_count, (
        f"t={t}, k={k}, N={N}, row={row_id}, swap=({pos_i},{pos_j})\n"
        f"delta_uc={delta.delta_uncovered}\n"
        f"state.uc={state.uncovered_count}, recomputed.uc={recomputed.uncovered_count}"
    )
    assert state.singleton_count == recomputed.singleton_count
    np.testing.assert_array_equal(state.coverage_count, recomputed.coverage_count)


@settings(max_examples=80, deadline=None)
@given(
    t=st.just(4),
    k=st.integers(4, 6),
    data=st.data(),
)
def test_apply_delta_equals_full_recompute_t4(t: int, k: int, data) -> None:
    """Differential-update correctness for t=4 — covers the (4,6+) frontier."""
    N = data.draw(st.integers(2, 4))
    rows = [list(data.draw(st.permutations(list(range(k))))) for _ in range(N)]
    state = full_recompute(np.array(rows, dtype=np.int64), t, k)

    row_id = data.draw(st.integers(0, N - 1))
    pos_i = data.draw(st.integers(0, k - 1))
    pos_j = data.draw(st.integers(0, k - 2))
    if pos_j >= pos_i:
        pos_j += 1

    delta = delta_for_swap(state, row_id, pos_i, pos_j)
    apply_swap(state, row_id, pos_i, pos_j, delta)
    recomputed = full_recompute(state.rows, t, k)

    assert state.uncovered_count == recomputed.uncovered_count, (
        f"t={t}, k={k}, N={N}, row={row_id}, swap=({pos_i},{pos_j})\n"
        f"delta_uc={delta.delta_uncovered}\n"
        f"state.uc={state.uncovered_count}, recomputed.uc={recomputed.uncovered_count}"
    )
    assert state.singleton_count == recomputed.singleton_count
    np.testing.assert_array_equal(state.coverage_count, recomputed.coverage_count)


@settings(max_examples=300, deadline=None)
@given(
    t=st.integers(2, 3),
    k=st.integers(3, 6),
    data=st.data(),
)
def test_rollback_restores_original(t: int, k: int, data) -> None:
    assume(k >= t)
    N = data.draw(st.integers(2, 5))
    rows = [list(data.draw(st.permutations(list(range(k))))) for _ in range(N)]
    state = full_recompute(np.array(rows, dtype=np.int64), t, k)
    original = copy_state(state)

    row_id = data.draw(st.integers(0, N - 1))
    pos_i = data.draw(st.integers(0, k - 1))
    pos_j = data.draw(st.integers(0, k - 2))
    if pos_j >= pos_i:
        pos_j += 1

    delta = delta_for_swap(state, row_id, pos_i, pos_j)
    apply_swap(state, row_id, pos_i, pos_j, delta)
    rollback_swap(state, row_id, pos_i, pos_j, delta)

    np.testing.assert_array_equal(state.rows, original.rows)
    np.testing.assert_array_equal(state.coverage_count, original.coverage_count)
    assert state.uncovered_count == original.uncovered_count
    assert state.singleton_count == original.singleton_count


@settings(max_examples=80, deadline=None)
@given(
    t=st.just(4),
    k=st.integers(4, 6),
    data=st.data(),
)
def test_rollback_restores_original_t4(t: int, k: int, data) -> None:
    """Rollback correctness for t=4 — covers the (4,6+) frontier."""
    N = data.draw(st.integers(2, 4))
    rows = [list(data.draw(st.permutations(list(range(k))))) for _ in range(N)]
    state = full_recompute(np.array(rows, dtype=np.int64), t, k)
    original = copy_state(state)

    row_id = data.draw(st.integers(0, N - 1))
    pos_i = data.draw(st.integers(0, k - 1))
    pos_j = data.draw(st.integers(0, k - 2))
    if pos_j >= pos_i:
        pos_j += 1

    delta = delta_for_swap(state, row_id, pos_i, pos_j)
    apply_swap(state, row_id, pos_i, pos_j, delta)
    rollback_swap(state, row_id, pos_i, pos_j, delta)

    np.testing.assert_array_equal(state.rows, original.rows)
    np.testing.assert_array_equal(state.coverage_count, original.coverage_count)
    assert state.uncovered_count == original.uncovered_count
    assert state.singleton_count == original.singleton_count
