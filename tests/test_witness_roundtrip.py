"""
Tests for the Witness round-trip: JSON serialization, schema validation,
canonical hash stability.
"""
import json
import pytest
import numpy as np

from scaforge.witness import Witness, make_witness


class TestWitnessRoundTrip:
    def _sample_witness(self) -> Witness:
        rows = [[0, 1, 2, 3], [3, 2, 1, 0], [1, 3, 0, 2]]
        return Witness(t=2, k=4, N=3, rows=rows)

    def test_to_dict_and_back(self):
        w = self._sample_witness()
        d = w.to_dict()
        w2 = Witness.from_dict(d)
        assert w2.t == w.t
        assert w2.k == w.k
        assert w2.N == w.N
        assert w2.rows == w.rows

    def test_to_json_and_back(self):
        w = self._sample_witness()
        j = w.to_json()
        w2 = Witness.from_json(j)
        assert w2.rows == w.rows

    def test_canonical_hash_stable(self):
        w = self._sample_witness()
        h1 = w.canonical_hash()
        h2 = w.canonical_hash()
        assert h1 == h2
        assert len(h1) == 64  # SHA-256 hex

    def test_canonical_hash_independent_of_metadata(self):
        rows = [[0, 1, 2], [2, 1, 0]]
        w1 = Witness(t=2, k=3, N=2, rows=rows, metadata={"seed": 1})
        w2 = Witness(t=2, k=3, N=2, rows=rows, metadata={"seed": 99, "notes": "extra"})
        # Canonical hash should not depend on metadata
        assert w1.canonical_hash() == w2.canonical_hash()

    def test_global_relabelling_preserves_canonical_hash(self):
        rows = [[0, 1, 2], [2, 1, 0]]
        w1 = Witness(t=2, k=3, N=2, rows=rows)
        # Apply bijection: 0→1, 1→2, 2→0
        mapping = [1, 2, 0]
        relabelled = [[mapping[s] for s in row] for row in rows]
        w2 = Witness(t=2, k=3, N=2, rows=relabelled)
        # Their canonical forms must represent equivalent arrays
        # (Both should produce the same canonical hash)
        assert w1.canonical_hash() == w2.canonical_hash()

    def test_schema_validation_catches_wrong_length(self):
        w = Witness(t=2, k=4, N=2, rows=[[0, 1, 2], [3, 2, 1, 0]])  # row 0 too short
        errors = w.validate_schema()
        assert len(errors) > 0

    def test_schema_validation_catches_non_permutation(self):
        w = Witness(t=2, k=3, N=1, rows=[[0, 0, 2]])
        errors = w.validate_schema()
        assert len(errors) > 0

    def test_schema_validation_passes_valid(self):
        w = self._sample_witness()
        errors = w.validate_schema()
        assert errors == []

    def test_from_dict_rejects_wrong_format(self):
        with pytest.raises(ValueError, match="Unknown witness format"):
            Witness.from_dict({"format": "unknown", "t": 2, "k": 3, "N": 1, "rows": [[0, 1, 2]]})

    def test_from_dict_rejects_invalid_rows(self):
        with pytest.raises(ValueError):
            Witness.from_dict({
                "format": "scaforge-witness-v1",
                "t": 2, "k": 3, "N": 1,
                "rows": [[0, 0, 2]],  # not a permutation
            })

    def test_make_witness_factory(self):
        rows = np.array([[0, 1, 2], [2, 1, 0]], dtype=np.int64)
        w = make_witness(rows, t=2, k=3, seed=42)
        assert w.t == 2
        assert w.k == 3
        assert w.N == 2
        assert w.metadata["seed"] == 42
        assert "created_utc" in w.metadata

    def test_save_and_load(self, tmp_path):
        rows = [[0, 1, 2], [2, 1, 0]]
        w = Witness(t=2, k=3, N=2, rows=rows)
        path = str(tmp_path / "test.json")
        w.save(path)
        w2 = Witness.from_file(path)
        assert w2.rows == w.rows
        assert w2.canonical_hash() == w.canonical_hash()
