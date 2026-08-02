"""Experiment result schema (Pydantic model)."""
from __future__ import annotations
from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field
import uuid


class ExperimentResult(BaseModel):
    run_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp_utc: str = Field(
        default_factory=lambda: datetime.utcnow().isoformat() + "Z"
    )
    git_commit: Optional[str] = None
    branch: Optional[str] = None
    hostname: Optional[str] = None
    cpu: Optional[str] = None
    python_version: Optional[str] = None

    t: int
    k: int
    N: int
    algorithm: str
    config_hash: Optional[str] = None
    seed: int
    budget_seconds: float

    iterations: Optional[int] = None
    runtime_seconds: Optional[float] = None
    best_uncovered: int
    best_singletons: int
    verified: bool = False
    witness_path: Optional[str] = None
    witness_sha256: Optional[str] = None
    parent_run_id: Optional[str] = None
    notes: str = ""

    class Config:
        extra = "allow"
