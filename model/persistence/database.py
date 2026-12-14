"""Pandas-backed CSV persistence with atomic writes and OOP repositories.

No PyQt imports live here. All data is persisted as CSV files inside the
configured storage directory (default ``storage/``):

- ``users.csv``        - user accounts and salted password hashes
- ``grasps.csv``       - legacy user-collected grasp rows (migrated into datasets)
- ``datasets.csv``     - index of named, owned datasets; rows in ``datasets/<id>.csv``
- ``shares.csv``       - who may read or edit which dataset / model
- ``reports.csv``      - saved summary reports
- ``activity_log.csv`` - audit trail of user actions (including denied attempts)
"""

from __future__ import annotations

import os
import re
import secrets
import tempfile
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd

from model.entities import DatasetInfo, LogEntry, Permission, ResourceType, Share, User
from model.exceptions import DatabaseError, NotFoundError

USER_COLUMNS = ["username", "role", "password_hash", "created_at", "active"]
LOG_COLUMNS = ["timestamp", "username", "action", "details", "resource_type", "resource_id", "outcome"]
REPORT_COLUMNS = ["report_id", "created_by", "created_at", "title", "content"]
DATASET_COLUMNS = ["dataset_id", "name", "owner", "created_at", "row_count", "parents"]
SHARE_COLUMNS = ["resource_type", "resource_id", "grantee", "permission", "granted_by", "granted_at"]

TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S UTC"
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_]+$")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime(TIMESTAMP_FORMAT)


class CsvDatabase:
    """Manages CSV tables in a directory using pandas with atomic saves."""

    def __init__(self, storage_dir: str | Path) -> None:
        self.storage_dir = Path(storage_dir)
        try:
            self.storage_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise DatabaseError(f"Could not create storage directory '{self.storage_dir}': {exc}") from exc

    def table_path(self, name: str) -> Path:
        filename = name if name.endswith(".csv") else f"{name}.csv"
        return self.storage_dir / filename

    def ensure_table(self, name: str, columns: Iterable[str]) -> Path:
        path = self.table_path(name)
        if not path.exists():
            self.write_table(name, pd.DataFrame(columns=list(columns)))
        return path

    def read_table(self, name: str, columns: Iterable[str] | None = None) -> pd.DataFrame:
        path = self.table_path(name)
        if not path.exists():
            return pd.DataFrame(columns=list(columns) if columns else [])
        try:
            frame = pd.read_csv(path)
        except pd.errors.EmptyDataError:
            return pd.DataFrame(columns=list(columns) if columns else [])
        except Exception as exc:
            raise DatabaseError(f"Failed to read '{path.name}': {exc}") from exc

        if columns:
            for col in columns:
                if col not in frame.columns:
                    frame[col] = pd.NA
        return frame

    def write_table(self, name: str, frame: pd.DataFrame) -> Path:
        path = self.table_path(name)
        try:
            self.storage_dir.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}_", suffix=".tmp", dir=self.storage_dir)
            os.close(fd)
            tmp_path = Path(tmp_name)
            try:
                frame.to_csv(tmp_path, index=False)
                os.replace(tmp_path, path)
            except Exception:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
                raise
        except Exception as exc:
            raise DatabaseError(f"Failed to save '{path.name}': {exc}") from exc
        return path

    def delete_table(self, name: str) -> None:
        try:
            self.table_path(name).unlink(missing_ok=True)
        except OSError as exc:
            raise DatabaseError(f"Failed to delete '{name}': {exc}") from exc


class CsvRepository:
    """Base class for repositories that keep one fixed-schema table.

    Subclasses set ``TABLE`` and ``COLUMNS`` and may override ``_normalise`` to
    coerce column types; loading, appending and saving are shared here.
    """

    TABLE: str = ""
    COLUMNS: list[str] = []

    def __init__(self, db: CsvDatabase) -> None:
        self._db = db
        self._db.ensure_table(self.TABLE, self.COLUMNS)

    def _normalise(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Default: every column as a string, missing values as ''."""
        for col in self.COLUMNS:
            frame[col] = frame[col].fillna("").astype(str)
        return frame

    def _load(self) -> pd.DataFrame:
        frame = self._db.read_table(self.TABLE, self.COLUMNS)
        if frame.empty:
            return pd.DataFrame(columns=self.COLUMNS)
        return self._normalise(frame)[self.COLUMNS]

    def _save(self, frame: pd.DataFrame) -> None:
        self._db.write_table(self.TABLE, frame.reset_index(drop=True))

    def _append_rows(self, rows: list[dict]) -> None:
        frame = self._load()
        new_rows = pd.DataFrame(rows, columns=self.COLUMNS)
        self._save(new_rows if frame.empty else pd.concat([frame, new_rows], ignore_index=True))

    @staticmethod
    def _ci_equals(series: pd.Series, value: str) -> pd.Series:
        """Case-insensitive equality mask (usernames are case-insensitive)."""
        return series.astype(str).str.lower() == str(value).strip().lower()


class UserRepository(CsvRepository):
    """CRUD operations for ``users.csv`` backed by pandas."""

    TABLE = "users"
    COLUMNS = USER_COLUMNS

    def _normalise(self, frame: pd.DataFrame) -> pd.DataFrame:
        for col in ("username", "role", "password_hash", "created_at"):
            frame[col] = frame[col].astype(str)
        frame["active"] = frame["active"].apply(self._to_bool)
        return frame

    @staticmethod
    def _to_bool(value: object) -> bool:
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in {"true", "1", "yes"}

    @staticmethod
    def _row_to_user(row: pd.Series) -> User:
        return User(
            username=str(row["username"]),
            role=str(row["role"]),
            password_hash=str(row["password_hash"]),
            created_at=str(row["created_at"]),
            active=bool(row["active"]),
        )

    def list_all(self) -> list[User]:
        frame = self._load()
        return [self._row_to_user(row) for _, row in frame.iterrows()]

    def find_by_username(self, username: str) -> User | None:
        frame = self._load()
        matches = frame[self._ci_equals(frame["username"], username)]
        if matches.empty:
            return None
        return self._row_to_user(matches.iloc[0])

    def has_any_admin(self) -> bool:
        return self.count_active_admins() > 0

    def count_active_admins(self) -> int:
        frame = self._load()
        if frame.empty:
            return 0
        return int(((frame["role"] == "admin") & (frame["active"])).sum())

    def add(self, user: User) -> User:
        self._append_rows([{
            "username": user.username,
            "role": user.role,
            "password_hash": user.password_hash,
            "created_at": user.created_at,
            "active": bool(user.active),
        }])
        return user

    def update(self, user: User) -> User:
        frame = self._load()
        mask = self._ci_equals(frame["username"], user.username)
        if not mask.any():
            raise DatabaseError(f"User '{user.username}' does not exist.")
        frame.loc[mask, ["role", "password_hash", "created_at", "active"]] = [
            user.role,
            user.password_hash,
            user.created_at,
            bool(user.active),
        ]
        self._save(frame)
        return user

    def delete(self, username: str) -> None:
        frame = self._load()
        mask = self._ci_equals(frame["username"], username)
        if not mask.any():
            raise DatabaseError(f"User '{username}' does not exist.")
        self._save(frame[~mask])


class GraspRepository:
    """Legacy store of user-generated grasp rows in ``grasps.csv``.

    Kept only so ``DatasetService.migrate_legacy`` can move old rows into
    per-user datasets; new rows are written to datasets instead.
    """

    TABLE = "grasps"

    def __init__(self, db: CsvDatabase) -> None:
        self._db = db

    @property
    def path(self) -> Path:
        return self._db.table_path(self.TABLE)

    def has_records(self) -> bool:
        return self.path.exists() and not self.load_all().empty

    def load_all(self) -> pd.DataFrame:
        return self._db.read_table(self.TABLE)

    def append(self, frame: pd.DataFrame) -> int:
        if frame is None or frame.empty:
            return 0
        existing = self.load_all()
        if existing.empty:
            combined = frame.reset_index(drop=True)
        else:
            combined = pd.concat([existing, frame], ignore_index=True, sort=False)
        self._db.write_table(self.TABLE, combined)
        return len(frame)

    def replace(self, frame: pd.DataFrame) -> None:
        self._db.write_table(self.TABLE, frame.reset_index(drop=True))

    def archive(self) -> Path | None:
        """Rename ``grasps.csv`` to ``grasps.legacy.csv`` so it is not migrated twice."""
        if not self.path.exists():
            return None
        target = self.path.with_name("grasps.legacy.csv")
        try:
            os.replace(self.path, target)
        except OSError as exc:
            raise DatabaseError(f"Could not archive '{self.path.name}': {exc}") from exc
        return target


class ActivityLogRepository(CsvRepository):
    """Append-only audit log in ``activity_log.csv`` backed by pandas."""

    TABLE = "activity_log"
    COLUMNS = LOG_COLUMNS

    def _normalise(self, frame: pd.DataFrame) -> pd.DataFrame:
        frame = super()._normalise(frame)
        frame.loc[frame["outcome"] == "", "outcome"] = "ok"  # rows written before outcomes existed
        return frame

    def log(
        self,
        username: str,
        action: str,
        details: str = "",
        *,
        resource_type: str = "",
        resource_id: str = "",
        outcome: str = "ok",
    ) -> LogEntry:
        entry = LogEntry(
            timestamp=utc_now_iso(),
            username=username or "system",
            action=action,
            details=details,
            resource_type=str(resource_type or ""),
            resource_id=str(resource_id or ""),
            outcome=outcome,
        )
        self._append_rows([{
            "timestamp": entry.timestamp,
            "username": entry.username,
            "action": entry.action,
            "details": entry.details,
            "resource_type": entry.resource_type,
            "resource_id": entry.resource_id,
            "outcome": entry.outcome,
        }])
        return entry

    def list_recent(self, username: str | None = None, limit: int = 200) -> pd.DataFrame:
        frame = self._load()
        if frame.empty:
            return frame
        if username is not None:
            frame = frame[self._ci_equals(frame["username"], username)]
        return frame.tail(limit).iloc[::-1].reset_index(drop=True)

    def query(
        self,
        usernames: Iterable[str] | None = None,
        resource_ids: Iterable[str] | None = None,
        user: str | None = None,
        action: str | None = None,
        resource_type: str | None = None,
        outcome: str | None = None,
        since: str | None = None,
        until: str | None = None,
        text: str | None = None,
        limit: int | None = 1000,
    ) -> pd.DataFrame:
        """Newest-first log rows matching every given filter.

        ``usernames`` / ``resource_ids`` define the visible scope: a row is kept if
        its actor is in ``usernames`` OR its resource is in ``resource_ids``
        (both None = no scope restriction). The other filters narrow further.
        ``since`` / ``until`` are ``YYYY-MM-DD`` dates (inclusive).
        """
        frame = self._load()
        if frame.empty:
            return frame

        if usernames is not None or resource_ids is not None:
            names = {str(u).lower() for u in (usernames or [])}
            ids = {str(r) for r in (resource_ids or [])}
            in_scope = frame["username"].str.lower().isin(names) | (
                (frame["resource_id"] != "") & frame["resource_id"].isin(ids)
            )
            frame = frame[in_scope]
        if user:
            frame = frame[self._ci_equals(frame["username"], user)]
        if action:
            frame = frame[frame["action"] == action]
        if resource_type:
            frame = frame[frame["resource_type"] == resource_type]
        if outcome:
            frame = frame[frame["outcome"] == outcome]
        if since:
            frame = frame[frame["timestamp"].str[:10] >= since]
        if until:
            frame = frame[frame["timestamp"].str[:10] <= until]
        if text:
            needle = text.strip().lower()
            haystack = (frame["details"] + " " + frame["resource_id"] + " " + frame["action"]).str.lower()
            frame = frame[haystack.str.contains(needle, regex=False)]

        frame = frame.iloc[::-1]
        if limit is not None:
            frame = frame.head(limit)
        return frame.reset_index(drop=True)

    def distinct(self, column: str) -> list[str]:
        """Sorted distinct non-empty values of a column (for filter drop-downs)."""
        frame = self._load()
        if frame.empty:
            return []
        return sorted(v for v in frame[column].unique() if v)


class ReportRepository(CsvRepository):
    """Stores user-generated reports in ``reports.csv`` backed by pandas."""

    TABLE = "reports"
    COLUMNS = REPORT_COLUMNS

    def add(self, report_id: str, created_by: str, title: str, content: str) -> dict[str, str]:
        record = {
            "report_id": report_id,
            "created_by": created_by,
            "created_at": utc_now_iso(),
            "title": title,
            "content": content,
        }
        self._append_rows([record])
        return record

    def list_for(self, username: str | None = None) -> pd.DataFrame:
        frame = self._load()
        if frame.empty:
            return frame
        if username is not None:
            frame = frame[self._ci_equals(frame["created_by"], username)]
        return frame.iloc[::-1].reset_index(drop=True)

    def find(self, report_id: str) -> dict[str, str] | None:
        frame = self._load()
        matches = frame[frame["report_id"] == report_id]
        if matches.empty:
            return None
        row = matches.iloc[0]
        return {col: str(row[col]) for col in REPORT_COLUMNS}

    def delete(self, report_id: str) -> None:
        frame = self._load()
        mask = frame["report_id"] == report_id
        if not mask.any():
            raise DatabaseError(f"Report '{report_id}' not found.")
        self._save(frame[~mask])


class DatasetRepository(CsvRepository):
    """Index of datasets in ``datasets.csv``; each dataset's rows in ``datasets/<id>.csv``.

    File paths are built from generated ids only, never from user input.
    """

    TABLE = "datasets"
    COLUMNS = DATASET_COLUMNS
    ROWS_FOLDER = "datasets"

    def __init__(self, db: CsvDatabase) -> None:
        super().__init__(db)
        self._rows_db = CsvDatabase(db.storage_dir / self.ROWS_FOLDER)

    @staticmethod
    def new_id() -> str:
        return f"ds_{secrets.token_hex(6)}"

    @staticmethod
    def _check_id(dataset_id: str) -> str:
        if not dataset_id or not _SAFE_ID_RE.match(str(dataset_id)):
            raise NotFoundError(f"Dataset '{dataset_id}' not found.")
        return str(dataset_id)

    def _normalise(self, frame: pd.DataFrame) -> pd.DataFrame:
        frame = super()._normalise(frame)
        frame["row_count"] = pd.to_numeric(frame["row_count"], errors="coerce").fillna(0).astype(int)
        return frame

    @staticmethod
    def _row_to_info(row: pd.Series) -> DatasetInfo:
        parents = tuple(p for p in str(row["parents"]).split(";") if p)
        return DatasetInfo(
            dataset_id=str(row["dataset_id"]),
            name=str(row["name"]),
            owner=str(row["owner"]),
            created_at=str(row["created_at"]),
            row_count=int(row["row_count"]),
            parents=parents,
        )

    @staticmethod
    def _info_to_row(info: DatasetInfo) -> dict:
        return {
            "dataset_id": info.dataset_id,
            "name": info.name,
            "owner": info.owner,
            "created_at": info.created_at,
            "row_count": int(info.row_count),
            "parents": ";".join(info.parents),
        }

    def list_all(self) -> list[DatasetInfo]:
        return [self._row_to_info(row) for _, row in self._load().iterrows()]

    def find(self, dataset_id: str) -> DatasetInfo | None:
        frame = self._load()
        matches = frame[frame["dataset_id"] == str(dataset_id)]
        if matches.empty:
            return None
        return self._row_to_info(matches.iloc[0])

    def add(self, info: DatasetInfo, rows: pd.DataFrame) -> DatasetInfo:
        self._check_id(info.dataset_id)
        if self.find(info.dataset_id) is not None:
            raise DatabaseError(f"Dataset '{info.dataset_id}' already exists.")
        self._rows_db.write_table(info.dataset_id, rows)
        stored = replace(info, row_count=len(rows))
        self._append_rows([self._info_to_row(stored)])
        return stored

    def update(self, info: DatasetInfo) -> DatasetInfo:
        frame = self._load()
        mask = frame["dataset_id"] == info.dataset_id
        if not mask.any():
            raise NotFoundError(f"Dataset '{info.dataset_id}' not found.")
        row = self._info_to_row(info)
        frame.loc[mask, list(row)] = list(row.values())
        self._save(frame)
        return info

    def delete(self, dataset_id: str) -> None:
        frame = self._load()
        mask = frame["dataset_id"] == str(dataset_id)
        if not mask.any():
            raise NotFoundError(f"Dataset '{dataset_id}' not found.")
        self._save(frame[~mask])
        self._rows_db.delete_table(self._check_id(dataset_id))

    def read_rows(self, dataset_id: str) -> pd.DataFrame:
        return self._rows_db.read_table(self._check_id(dataset_id))

    def write_rows(self, dataset_id: str, rows: pd.DataFrame) -> DatasetInfo:
        """Replace a dataset's rows and keep its row count in the index in sync."""
        info = self.find(dataset_id)
        if info is None:
            raise NotFoundError(f"Dataset '{dataset_id}' not found.")
        self._rows_db.write_table(self._check_id(dataset_id), rows.reset_index(drop=True))
        return self.update(replace(info, row_count=len(rows)))


class ShareRepository(CsvRepository):
    """Grants of read / edit access in ``shares.csv`` (one row per resource + grantee)."""

    TABLE = "shares"
    COLUMNS = SHARE_COLUMNS

    @staticmethod
    def _row_to_share(row: pd.Series) -> Share:
        return Share(
            resource_type=ResourceType(str(row["resource_type"])),
            resource_id=str(row["resource_id"]),
            grantee=str(row["grantee"]),
            permission=Permission.parse(row["permission"]),
            granted_by=str(row["granted_by"]),
            granted_at=str(row["granted_at"]),
        )

    def _mask(self, frame: pd.DataFrame, rtype: ResourceType, rid: str) -> pd.Series:
        return (frame["resource_type"] == ResourceType(rtype).value) & (frame["resource_id"] == str(rid))

    def find(self, rtype: ResourceType, rid: str, grantee: str) -> Share | None:
        frame = self._load()
        matches = frame[self._mask(frame, rtype, rid) & self._ci_equals(frame["grantee"], grantee)]
        return None if matches.empty else self._row_to_share(matches.iloc[0])

    def upsert(self, share: Share) -> bool:
        """Insert or replace the grant. Returns True if it was new."""
        frame = self._load()
        mask = self._mask(frame, share.resource_type, share.resource_id) & self._ci_equals(
            frame["grantee"], share.grantee
        )
        existed = bool(mask.any())
        if existed:
            frame = frame[~mask]
        new_row = pd.DataFrame([{
            "resource_type": share.resource_type.value,
            "resource_id": share.resource_id,
            "grantee": share.grantee,
            "permission": int(share.permission),
            "granted_by": share.granted_by,
            "granted_at": share.granted_at,
        }], columns=self.COLUMNS)
        self._save(new_row if frame.empty else pd.concat([frame, new_row], ignore_index=True))
        return not existed

    def delete(self, rtype: ResourceType, rid: str, grantee: str) -> bool:
        frame = self._load()
        mask = self._mask(frame, rtype, rid) & self._ci_equals(frame["grantee"], grantee)
        if not mask.any():
            return False
        self._save(frame[~mask])
        return True

    def for_resource(self, rtype: ResourceType, rid: str) -> list[Share]:
        frame = self._load()
        return [self._row_to_share(row) for _, row in frame[self._mask(frame, rtype, rid)].iterrows()]

    def for_grantee(self, username: str, rtype: ResourceType | None = None) -> list[Share]:
        frame = self._load()
        mask = self._ci_equals(frame["grantee"], username)
        if rtype is not None:
            mask &= frame["resource_type"] == ResourceType(rtype).value
        return [self._row_to_share(row) for _, row in frame[mask].iterrows()]

    def delete_for_resource(self, rtype: ResourceType, rid: str) -> int:
        frame = self._load()
        mask = self._mask(frame, rtype, rid)
        if mask.any():
            self._save(frame[~mask])
        return int(mask.sum())

    def delete_for_user(self, username: str) -> int:
        """Remove every grant given to `username` (used when an account is deleted)."""
        frame = self._load()
        mask = self._ci_equals(frame["grantee"], username)
        if mask.any():
            self._save(frame[~mask])
        return int(mask.sum())
