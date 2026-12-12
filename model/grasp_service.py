"""Grasp dataset loading, ownership enforcement, filtering, and CSV import/export."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import DATA_DIR, DEFAULT_DATASET_PATH, STORAGE_DIR
from model.entities import GraspSummary, User
from model.exceptions import DatabaseError, PermissionDeniedError, ValidationError
from model.persistence.database import ActivityLogRepository, GraspRepository, utc_now_iso


class GraspService:
    """High-level operations on grasp CSV datasets using pandas with user ownership."""

    def __init__(
        self,
        grasps: GraspRepository,
        logs: ActivityLogRepository,
        default_dataset_path: Path = DEFAULT_DATASET_PATH,
    ) -> None:
        self._grasps = grasps
        self._logs = logs
        self._default_dataset_path = Path(default_dataset_path)

    @property
    def user_grasps_path(self) -> Path:
        return self._grasps.path

    @staticmethod
    def _is_grasp_dataset_csv(path: Path) -> bool:
        """Return True if *path* is a readable CSV containing a ``success`` label column."""
        try:
            cols = pd.read_csv(path, nrows=0).columns
        except Exception:
            return False
        return "success" in cols

    def available_datasets(self, include_user_grasps: bool = True) -> list[Path]:
        """Return existing grasp CSV dataset paths from data/ and storage/."""
        candidates: list[Path] = []
        if self._default_dataset_path.exists() and self._is_grasp_dataset_csv(self._default_dataset_path):
            candidates.append(self._default_dataset_path)
        if include_user_grasps and self._grasps.path.exists() and self._grasps.path not in candidates:
            candidates.append(self._grasps.path)
        for folder in (DATA_DIR, STORAGE_DIR):
            if not folder.exists():
                continue
            for csv_path in sorted(folder.glob("*.csv")):
                if csv_path.name in {"users.csv", "activity_log.csv", "reports.csv"}:
                    continue
                if not include_user_grasps and csv_path.resolve() == self._grasps.path.resolve():
                    continue
                if csv_path in candidates:
                    continue
                if self._is_grasp_dataset_csv(csv_path):
                    candidates.append(csv_path)
        return candidates

    def training_datasets(self) -> list[Path]:
        """Return valid grasp CSV datasets for ML training (excluding storage/grasps.csv)."""
        return self.available_datasets(include_user_grasps=False)

    def load_dataset(self, path: str | Path | None = None, actor: User | None = None) -> pd.DataFrame:
        target = Path(path) if path is not None else self._default_dataset_path
        if not target.exists():
            if self._grasps.has_records():
                frame = self._grasps.load_all()
            else:
                return pd.DataFrame()
        else:
            try:
                frame = pd.read_csv(target)
            except pd.errors.EmptyDataError:
                return pd.DataFrame()
            except Exception as exc:
                raise DatabaseError(f"Could not read dataset '{target}': {exc}") from exc

        # Enforce user-specific ownership on user-generated grasps.csv
        if (
            actor is not None
            and not actor.is_admin
            and "created_by" in frame.columns
            and target.resolve() == self._grasps.path.resolve()
        ):
            frame = frame[frame["created_by"].astype(str).str.lower() == actor.username.lower()].reset_index(drop=True)
        return frame

    def append_simulation_results(
        self,
        frame: pd.DataFrame,
        username: str,
        save_to: str | Path | None = None,
    ) -> int:
        if frame is None or frame.empty:
            return 0
        tagged = frame.copy()
        tagged["created_by"] = username
        tagged["created_at"] = utc_now_iso()
        added = self._grasps.append(tagged)
        if save_to is not None:
            dest = Path(save_to)
            dest.parent.mkdir(parents=True, exist_ok=True)
            tagged.to_csv(dest, index=False)
        self._logs.log(username, "simulation_saved", f"Saved {added} grasp rows (created_by={username}).")
        return added

    def delete_own_grasps(self, actor: User) -> int:
        """Delete all rows in storage/grasps.csv owned by `actor` (or all rows if admin)."""
        if actor is None:
            raise PermissionDeniedError("Sign in to manage grasp records.")
        existing = self._grasps.load_all()
        if existing.empty:
            return 0
        if actor.is_admin:
            removed = len(existing)
            self._grasps.replace(existing.iloc[0:0])
        elif "created_by" in existing.columns:
            mask = existing["created_by"].astype(str).str.lower() == actor.username.lower()
            removed = int(mask.sum())
            self._grasps.replace(existing[~mask].reset_index(drop=True))
        else:
            removed = 0
        if removed:
            self._logs.log(actor.username, "delete_grasps", f"Deleted {removed} stored grasp rows.")
        return removed

    def import_csv(self, source_path: str | Path, username: str) -> pd.DataFrame:
        src = Path(source_path)
        if not src.exists():
            raise ValidationError(f"File not found: {src}")
        try:
            frame = pd.read_csv(src)
        except Exception as exc:
            raise DatabaseError(f"Could not parse CSV '{src.name}': {exc}") from exc
        if frame.empty:
            raise ValidationError("The selected CSV file is empty.")
        tagged = frame.copy()
        tagged["created_by"] = username
        tagged["created_at"] = utc_now_iso()
        self._grasps.append(tagged)
        self._logs.log(username, "import_csv", f"Imported {len(tagged)} rows from '{src.name}'.")
        return tagged

    def export_csv(self, frame: pd.DataFrame, destination: str | Path, username: str) -> Path:
        if frame is None or frame.empty:
            raise ValidationError("There are no rows to export.")
        dest = Path(destination)
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(dest, index=False)
        except Exception as exc:
            raise DatabaseError(f"Could not export CSV to '{dest}': {exc}") from exc
        self._logs.log(username, "export_csv", f"Exported {len(frame)} rows to '{dest.name}'.")
        return dest

    @staticmethod
    def filter_grasps(
        frame: pd.DataFrame,
        gripper: str | None = None,
        obj: str | None = None,
        outcome: str | None = None,
    ) -> pd.DataFrame:
        if frame is None or frame.empty:
            return pd.DataFrame()
        out = frame
        if gripper and gripper != "All" and "gripper" in out.columns:
            out = out[out["gripper"].astype(str) == gripper]
        if obj and obj != "All" and "object" in out.columns:
            out = out[out["object"].astype(str) == obj]
        if outcome and outcome != "All" and "success" in out.columns:
            target = 1 if outcome == "Success" else 0
            out = out[out["success"].astype(int) == target]
        return out.reset_index(drop=True)

    @staticmethod
    def summarize(frame: pd.DataFrame) -> GraspSummary:
        if frame is None or frame.empty:
            return GraspSummary(0, 0, 0, 0.0, (), ())
        total = len(frame)
        if "success" in frame.columns:
            successes = int((frame["success"].astype(int) == 1).sum())
            failures = total - successes
            rate = successes / total if total else 0.0
        else:
            successes, failures, rate = 0, 0, 0.0
        grippers = tuple(sorted(frame["gripper"].dropna().astype(str).unique())) if "gripper" in frame.columns else ()
        objects = tuple(sorted(frame["object"].dropna().astype(str).unique())) if "object" in frame.columns else ()
        return GraspSummary(total, successes, failures, rate, grippers, objects)
