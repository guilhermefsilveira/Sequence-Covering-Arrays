"""
Leaderboard: tracks best results per (t, k, N) triple.
Backed by experiments/leaderboard.csv.
"""
from __future__ import annotations
import csv
from pathlib import Path
from datetime import date
from typing import Optional
from dataclasses import dataclass


_DEFAULT_LEADERBOARD = (
    Path(__file__).parent.parent.parent.parent / "experiments" / "leaderboard.csv"
)

FIELDS = [
    "t", "k", "N", "best_uncovered", "best_singletons",
    "algorithm", "seed", "run_id", "verified", "witness_path", "timestamp_utc",
]


@dataclass
class LeaderboardEntry:
    t: int
    k: int
    N: int
    best_uncovered: int
    best_singletons: int
    algorithm: str
    seed: int
    run_id: str = ""
    verified: bool = False
    witness_path: str = ""
    timestamp_utc: str = ""


def load_leaderboard(path: Path = _DEFAULT_LEADERBOARD) -> list[LeaderboardEntry]:
    if not path.exists():
        return []
    entries = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            entries.append(LeaderboardEntry(
                t=int(row["t"]),
                k=int(row["k"]),
                N=int(row["N"]),
                best_uncovered=int(row["best_uncovered"]),
                best_singletons=int(row["best_singletons"]),
                algorithm=row["algorithm"],
                seed=int(row["seed"]),
                run_id=row.get("run_id", ""),
                verified=row.get("verified", "false").lower() == "true",
                witness_path=row.get("witness_path", ""),
                timestamp_utc=row.get("timestamp_utc", ""),
            ))
    return entries


def save_leaderboard(
    entries: list[LeaderboardEntry], path: Path = _DEFAULT_LEADERBOARD
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for e in entries:
            writer.writerow({
                "t": e.t, "k": e.k, "N": e.N,
                "best_uncovered": e.best_uncovered,
                "best_singletons": e.best_singletons,
                "algorithm": e.algorithm,
                "seed": e.seed,
                "run_id": e.run_id,
                "verified": str(e.verified).lower(),
                "witness_path": e.witness_path,
                "timestamp_utc": e.timestamp_utc,
            })


def update_leaderboard(
    entry: LeaderboardEntry, path: Path = _DEFAULT_LEADERBOARD
) -> None:
    entries = load_leaderboard(path)
    for existing in entries:
        if existing.t == entry.t and existing.k == entry.k and existing.N == entry.N:
            if (entry.best_uncovered, entry.best_singletons) < (
                existing.best_uncovered, existing.best_singletons
            ):
                existing.__dict__.update(entry.__dict__)
            save_leaderboard(entries, path)
            return
    entries.append(entry)
    save_leaderboard(entries, path)
