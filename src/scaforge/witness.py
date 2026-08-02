"""
Witness file format for SCA constructions.

Format: scaforge-witness-v1 (JSON)
Canonical hash excludes mutable metadata fields.
"""
from __future__ import annotations
import json
import hashlib
from datetime import datetime, timezone
from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass
class Witness:
    t: int
    k: int
    N: int
    rows: list[list[int]]
    metadata: dict = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate_schema(self) -> list[str]:
        errors: list[str] = []
        if not isinstance(self.t, int) or self.t < 1:
            errors.append("t must be a positive integer")
        if not isinstance(self.k, int) or self.k < self.t:
            errors.append(f"k must be >= t ({self.t})")
        if not isinstance(self.N, int) or self.N < 1:
            errors.append("N must be a positive integer")
        if len(self.rows) != self.N:
            errors.append(f"rows length {len(self.rows)} != N {self.N}")
        for i, row in enumerate(self.rows):
            if len(row) != self.k:
                errors.append(f"row {i}: length {len(row)} != k {self.k}")
                continue
            if sorted(row) != list(range(self.k)):
                errors.append(
                    f"row {i} is not a valid permutation of [0..{self.k - 1}]"
                )
        return errors

    # ------------------------------------------------------------------
    # Canonicalisation and hashing
    # ------------------------------------------------------------------

    def canonical_rows(self) -> list[list[int]]:
        """
        Canonical form: fix first row to identity (0 1 2 ... k-1) by applying
        the relabelling that maps row 0 to the identity, then sort remaining rows.
        Preserves SCA validity by a global symbol relabelling.
        """
        if not self.rows:
            return []
        first = self.rows[0]
        # Build relabelling: new_label[first[pos]] = pos
        relabel = [0] * self.k
        for pos, sym in enumerate(first):
            relabel[sym] = pos
        relabelled = [[relabel[sym] for sym in row] for row in self.rows]
        # Fix first row, sort the rest
        rest = sorted(relabelled[1:])
        return [relabelled[0]] + rest

    def canonical_hash(self) -> str:
        """SHA-256 of the canonical mathematical content."""
        content = {
            "format": "scaforge-witness-v1",
            "t": self.t,
            "k": self.k,
            "N": self.N,
            "rows": self.canonical_rows(),
        }
        data = json.dumps(content, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(data.encode()).hexdigest()

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "format": "scaforge-witness-v1",
            "t": self.t,
            "k": self.k,
            "N": self.N,
            "rows": self.rows,
            "metadata": self.metadata,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def save(self, path: str) -> None:
        import pathlib
        pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_json())

    @classmethod
    def from_dict(cls, data: dict) -> Witness:
        fmt = data.get("format", "")
        if fmt != "scaforge-witness-v1":
            raise ValueError(f"Unknown witness format: {fmt!r}")
        if not isinstance(data.get("t"), int):
            raise ValueError("Missing or invalid field: t")
        if not isinstance(data.get("k"), int):
            raise ValueError("Missing or invalid field: k")
        if not isinstance(data.get("N"), int):
            raise ValueError("Missing or invalid field: N")
        if not isinstance(data.get("rows"), list):
            raise ValueError("Missing or invalid field: rows")
        w = cls(
            t=data["t"],
            k=data["k"],
            N=data["N"],
            rows=data["rows"],
            metadata=data.get("metadata", {}),
        )
        errors = w.validate_schema()
        if errors:
            raise ValueError("Witness schema errors:\n" + "\n".join(errors))
        return w

    @classmethod
    def from_json(cls, text: str) -> Witness:
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON: {exc}") from exc
        return cls.from_dict(data)

    @classmethod
    def from_file(cls, path: str) -> Witness:
        with open(path, encoding="utf-8") as f:
            return cls.from_json(f.read())


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def make_witness(
    rows: np.ndarray,
    t: int,
    k: int,
    generated_by: str = "scaforge",
    seed: Optional[int] = None,
    git_commit: Optional[str] = None,
    notes: str = "",
) -> Witness:
    metadata: dict = {
        "generated_by": generated_by,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    if seed is not None:
        metadata["seed"] = seed
    if git_commit:
        metadata["git_commit"] = git_commit
    if notes:
        metadata["notes"] = notes

    return Witness(
        t=t, k=k, N=len(rows),
        rows=rows.tolist() if hasattr(rows, "tolist") else list(rows),
        metadata=metadata,
    )
