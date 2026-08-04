"""
Bounds database management.

Reads and writes data/bounds.csv.
Tracks best known upper bounds with provenance.
"""
from __future__ import annotations
import csv
import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Optional


_DEFAULT_BOUNDS_PATH = Path(__file__).parent.parent.parent / "data" / "bounds.csv"

FIELDNAMES = [
    "t", "k", "best_upper_bound", "lower_bound",
    "source_title", "source_year", "doi_or_url",
    "verified_on", "status", "notes",
]


@dataclass
class BoundEntry:
    t: int
    k: int
    best_upper_bound: int
    lower_bound: Optional[int] = None
    source_title: str = ""
    source_year: Optional[int] = None
    doi_or_url: str = ""
    verified_on: str = ""
    status: str = "known"
    notes: str = ""

    def as_dict(self) -> dict:
        return {
            "t": self.t,
            "k": self.k,
            "best_upper_bound": self.best_upper_bound,
            "lower_bound": self.lower_bound if self.lower_bound is not None else "",
            "source_title": self.source_title,
            "source_year": self.source_year if self.source_year is not None else "",
            "doi_or_url": self.doi_or_url,
            "verified_on": self.verified_on,
            "status": self.status,
            "notes": self.notes,
        }


def load_bounds(path: Path = _DEFAULT_BOUNDS_PATH) -> list[BoundEntry]:
    if not path.exists():
        return []
    entries: list[BoundEntry] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            entries.append(BoundEntry(
                t=int(row["t"]),
                k=int(row["k"]),
                best_upper_bound=int(row["best_upper_bound"]),
                lower_bound=int(row["lower_bound"]) if row.get("lower_bound") else None,
                source_title=row.get("source_title", ""),
                source_year=int(row["source_year"]) if row.get("source_year") else None,
                doi_or_url=row.get("doi_or_url", ""),
                verified_on=row.get("verified_on", ""),
                status=row.get("status", "known"),
                notes=row.get("notes", ""),
            ))
    return entries


def save_bounds(entries: list[BoundEntry], path: Path = _DEFAULT_BOUNDS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for e in entries:
            writer.writerow(e.as_dict())


def get_bound(
    t: int, k: int, path: Path = _DEFAULT_BOUNDS_PATH
) -> Optional[BoundEntry]:
    for entry in load_bounds(path):
        if entry.t == t and entry.k == k:
            return entry
    return None


def update_bound(
    t: int, k: int, new_N: int,
    source_title: str = "SCAForge",
    status: str = "↓ New internal best",
    notes: str = "",
    path: Path = _DEFAULT_BOUNDS_PATH,
) -> None:
    """Add or update a bound. Never overwrites literature-verified entries."""
    entries = load_bounds(path)
    today = date.today().isoformat()
    for e in entries:
        if e.t == t and e.k == k:
            # exact and known entries are read-only — the bound is proven tight
            if e.status in ("known", "exact"):
                return
            if new_N < e.best_upper_bound:
                e.best_upper_bound = new_N
                e.source_title = source_title
                e.verified_on = today
                e.status = status
                e.notes = notes
            save_bounds(entries, path)
            return
    # New entry
    entries.append(BoundEntry(
        t=t, k=k, best_upper_bound=new_N,
        source_title=source_title,
        verified_on=today,
        status=status,
        notes=notes,
    ))
    save_bounds(entries, path)
