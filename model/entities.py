"""Core domain entities (pure Python dataclasses, no PyQt)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class User:
    username: str
    role: str
    password_hash: str
    created_at: str
    active: bool = True

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"


@dataclass(frozen=True)
class LogEntry:
    timestamp: str
    username: str
    action: str
    details: str


@dataclass(frozen=True)
class GraspSummary:
    total: int
    successes: int
    failures: int
    success_rate: float
    grippers: tuple[str, ...]
    objects: tuple[str, ...]
