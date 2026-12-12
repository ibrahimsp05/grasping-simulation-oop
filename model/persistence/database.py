"""Pandas-backed CSV persistence with atomic writes and OOP repositories.

No PyQt imports live here. All data is persisted as CSV files inside the
configured storage directory (default ``storage/``):

- ``users.csv``        — user accounts and salted password hashes
- ``grasps.csv``       — user-collected / imported grasp records
- ``activity_log.csv`` — audit trail of user actions
"""

from __future__ import annotations

import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd

from model.entities import LogEntry, User
from model.exceptions import DatabaseError

USER_COLUMNS = ["username", "role", "password_hash", "created_at", "active"]
LOG_COLUMNS = ["timestamp", "username", "action", "details"]
REPORT_COLUMNS = ["report_id", "created_by", "created_at", "title", "content"]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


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


class UserRepository:
    """CRUD operations for ``users.csv`` backed by pandas."""

    TABLE = "users"

    def __init__(self, db: CsvDatabase) -> None:
        self._db = db
        self._db.ensure_table(self.TABLE, USER_COLUMNS)

    def _load(self) -> pd.DataFrame:
        frame = self._db.read_table(self.TABLE, USER_COLUMNS)
        if frame.empty:
            return pd.DataFrame(columns=USER_COLUMNS)
        frame["username"] = frame["username"].astype(str)
        frame["role"] = frame["role"].astype(str)
        frame["password_hash"] = frame["password_hash"].astype(str)
        frame["created_at"] = frame["created_at"].astype(str)
        frame["active"] = frame["active"].apply(self._to_bool)
        return frame[USER_COLUMNS]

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
        matches = frame[frame["username"].str.lower() == username.strip().lower()]
        if matches.empty:
            return None
        return self._row_to_user(matches.iloc[0])

    def has_any_admin(self) -> bool:
        frame = self._load()
        if frame.empty:
            return False
        return bool(((frame["role"] == "admin") & (frame["active"])).any())

    def count_active_admins(self) -> int:
        frame = self._load()
        if frame.empty:
            return 0
        return int(((frame["role"] == "admin") & (frame["active"])).sum())

    def add(self, user: User) -> User:
        frame = self._load()
        new_row = pd.DataFrame([{
            "username": user.username,
            "role": user.role,
            "password_hash": user.password_hash,
            "created_at": user.created_at,
            "active": bool(user.active),
        }])
        updated = pd.concat([frame, new_row], ignore_index=True)
        self._db.write_table(self.TABLE, updated)
        return user

    def update(self, user: User) -> User:
        frame = self._load()
        mask = frame["username"].str.lower() == user.username.lower()
        if not mask.any():
            raise DatabaseError(f"User '{user.username}' does not exist.")
        frame.loc[mask, ["role", "password_hash", "created_at", "active"]] = [
            user.role,
            user.password_hash,
            user.created_at,
            bool(user.active),
        ]
        self._db.write_table(self.TABLE, frame)
        return user

    def delete(self, username: str) -> None:
        frame = self._load()
        mask = frame["username"].str.lower() == username.lower()
        if not mask.any():
            raise DatabaseError(f"User '{username}' does not exist.")
        self._db.write_table(self.TABLE, frame[~mask].reset_index(drop=True))


class GraspRepository:
    """Stores user-generated and imported grasp rows in ``grasps.csv``."""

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


class ActivityLogRepository:
    """Append-only audit log in ``activity_log.csv`` backed by pandas."""

    TABLE = "activity_log"

    def __init__(self, db: CsvDatabase) -> None:
        self._db = db
        self._db.ensure_table(self.TABLE, LOG_COLUMNS)

    def log(self, username: str, action: str, details: str = "") -> LogEntry:
        entry = LogEntry(
            timestamp=utc_now_iso(),
            username=username or "system",
            action=action,
            details=details,
        )
        frame = self._db.read_table(self.TABLE, LOG_COLUMNS)
        new_row = pd.DataFrame([{
            "timestamp": entry.timestamp,
            "username": entry.username,
            "action": entry.action,
            "details": entry.details,
        }])
        updated = pd.concat([frame, new_row], ignore_index=True)
        self._db.write_table(self.TABLE, updated)
        return entry

    def list_recent(self, username: str | None = None, limit: int = 200) -> pd.DataFrame:
        frame = self._db.read_table(self.TABLE, LOG_COLUMNS)
        if frame.empty:
            return pd.DataFrame(columns=LOG_COLUMNS)
        if username is not None:
            frame = frame[frame["username"].astype(str).str.lower() == username.lower()]
        return frame.tail(limit).iloc[::-1].reset_index(drop=True)


class ReportRepository:
    """Stores user-generated reports in ``reports.csv`` backed by pandas."""

    TABLE = "reports"

    def __init__(self, db: CsvDatabase) -> None:
        self._db = db
        self._db.ensure_table(self.TABLE, REPORT_COLUMNS)

    def _load(self) -> pd.DataFrame:
        frame = self._db.read_table(self.TABLE, REPORT_COLUMNS)
        if frame.empty:
            return pd.DataFrame(columns=REPORT_COLUMNS)
        for col in REPORT_COLUMNS:
            frame[col] = frame[col].fillna("").astype(str)
        return frame[REPORT_COLUMNS]

    def add(self, report_id: str, created_by: str, title: str, content: str) -> dict[str, str]:
        record = {
            "report_id": report_id,
            "created_by": created_by,
            "created_at": utc_now_iso(),
            "title": title,
            "content": content,
        }
        frame = self._load()
        updated = pd.concat([frame, pd.DataFrame([record])], ignore_index=True)
        self._db.write_table(self.TABLE, updated)
        return record

    def list_for(self, username: str | None = None) -> pd.DataFrame:
        frame = self._load()
        if frame.empty:
            return frame
        if username is not None:
            frame = frame[frame["created_by"].str.lower() == username.lower()]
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
        self._db.write_table(self.TABLE, frame[~mask].reset_index(drop=True))
