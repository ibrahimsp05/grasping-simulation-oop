"""Turns Model objects into display strings for the View (shared by several controllers)."""

from __future__ import annotations

from config import SYSTEM_OWNER
from model.entities import DatasetInfo, Permission, User


def owner_text(owner: str, actor: User) -> str:
    if owner == SYSTEM_OWNER:
        return "bundled"
    if owner.lower() == actor.username.lower():
        return "you"
    return owner


def dataset_label(info: DatasetInfo, level: Permission, actor: User) -> str:
    """e.g. 'cube run (you, Owner, 120 rows)' or 'team data (bob, Read-only, 80 rows)'."""
    return f"{info.name} ({owner_text(info.owner, actor)}, {level.label}, {info.row_count} rows)"


def dataset_choices(
    items: list[tuple[DatasetInfo, Permission]],
    actor: User,
    min_level: Permission = Permission.READ,
) -> list[tuple[str, str]]:
    """(label, dataset_id) pairs for drop-downs, keeping datasets with at least `min_level`."""
    return [(dataset_label(info, level, actor), info.dataset_id) for info, level in items if level >= min_level]
