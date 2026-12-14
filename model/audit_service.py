"""Audit trail queries with per-user visibility rules."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from config import AUDIT_QUERY_LIMIT
from model.entities import User
from model.exceptions import DatabaseError, PermissionDeniedError, ValidationError
from model.persistence.database import ActivityLogRepository
from model.sharing_service import SharingService

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
FILTER_KEYS = ("user", "action", "resource_type", "outcome", "since", "until", "text")


class AuditService:
    """Reads the audit log.

    Admins see every entry. Other users see their own actions plus every action
    anyone took on a dataset or model they own, so owners can follow what
    people they shared with did.
    """

    def __init__(self, logs: ActivityLogRepository, sharing: SharingService) -> None:
        self._logs = logs
        self._sharing = sharing

    @staticmethod
    def _check_date(value: str | None, label: str) -> str | None:
        if not value:
            return None
        if not _DATE_RE.match(value):
            raise ValidationError(f"The '{label}' date must look like YYYY-MM-DD.")
        return value

    def _scope(self, actor: User | None) -> dict:
        if actor is None:
            raise PermissionDeniedError("Please sign in first.")
        if actor.is_admin:
            return {}
        return {"usernames": [actor.username], "resource_ids": self._sharing.owned_ids(actor)}

    def query(self, actor: User | None, limit: int | None = AUDIT_QUERY_LIMIT, **filters: str | None) -> pd.DataFrame:
        """Newest-first visible entries matching `filters` (keys in FILTER_KEYS)."""
        unknown = set(filters) - set(FILTER_KEYS)
        if unknown:
            raise ValidationError(f"Unknown audit filters: {sorted(unknown)}")
        since = self._check_date(filters.get("since"), "from")
        until = self._check_date(filters.get("until"), "to")
        if since and until and since > until:
            raise ValidationError("The 'from' date must be on or before the 'to' date.")
        return self._logs.query(
            **self._scope(actor),
            user=filters.get("user") or None,
            action=filters.get("action") or None,
            resource_type=filters.get("resource_type") or None,
            outcome=filters.get("outcome") or None,
            since=since,
            until=until,
            text=filters.get("text") or None,
            limit=limit,
        )

    def filter_options(self, actor: User | None) -> dict[str, list[str]]:
        """Distinct values for the audit page's drop-downs, limited to what the actor may see."""
        visible = self._logs.query(**self._scope(actor), limit=None)
        columns = {"user": "username", "action": "action", "resource_type": "resource_type", "outcome": "outcome"}
        if visible.empty:
            return {key: [] for key in columns}
        return {key: sorted(v for v in visible[col].unique() if v) for key, col in columns.items()}

    def export_csv(self, actor: User | None, frame: pd.DataFrame, destination: str | Path) -> Path:
        self._scope(actor)
        if frame is None or frame.empty:
            raise ValidationError("There are no audit entries to export.")
        dest = Path(destination)
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(dest, index=False)
        except Exception as exc:
            raise DatabaseError(f"Could not export the audit log to '{dest}': {exc}") from exc
        self._logs.log(actor.username, "audit_exported", f"Exported {len(frame)} audit entries to '{dest.name}'.")
        return dest
