"""Core domain entities (pure Python dataclasses and enums, no PyQt)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum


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
    """One audit-trail row. Resource fields are empty for actions on no resource (e.g. login)."""

    timestamp: str
    username: str
    action: str
    details: str
    resource_type: str = ""
    resource_id: str = ""
    outcome: str = "ok"


@dataclass(frozen=True)
class GraspSummary:
    total: int
    successes: int
    failures: int
    success_rate: float
    grippers: tuple[str, ...]
    objects: tuple[str, ...]


class Permission(IntEnum):
    """Access levels, ordered so that a higher level includes every lower one."""

    NONE = 0
    READ = 1
    EDIT = 2
    OWNER = 3

    @property
    def label(self) -> str:
        """Plain-language name shown in the GUI (never conveyed by colour alone)."""
        return {
            Permission.NONE: "No access",
            Permission.READ: "Read-only",
            Permission.EDIT: "Can edit",
            Permission.OWNER: "Owner",
        }[self]

    @classmethod
    def grantable(cls) -> tuple["Permission", ...]:
        """Levels an owner may give to another user."""
        return (cls.READ, cls.EDIT)

    @classmethod
    def parse(cls, value: "str | int | Permission") -> "Permission":
        """Accept a Permission, its int value, or its (case-insensitive) name."""
        if isinstance(value, Permission):
            return value
        if isinstance(value, int) or str(value).isdigit():
            return cls(int(value))
        return cls[str(value).strip().upper()]


class ResourceType(str, Enum):
    """Kinds of user content that can be shared."""

    DATASET = "dataset"
    MODEL = "model"


@dataclass(frozen=True)
class DatasetInfo:
    """Index entry for one named, owned grasp dataset."""

    dataset_id: str
    name: str
    owner: str
    created_at: str
    row_count: int = 0
    parents: tuple[str, ...] = ()


@dataclass(frozen=True)
class Share:
    """A grant of `permission` on one resource to one user."""

    resource_type: ResourceType
    resource_id: str
    grantee: str
    permission: Permission
    granted_by: str
    granted_at: str


@dataclass(frozen=True)
class MergeResult:
    """Outcome of merging several datasets."""

    dataset: DatasetInfo
    rows_in: int
    duplicates_dropped: int
    rows_out: int
