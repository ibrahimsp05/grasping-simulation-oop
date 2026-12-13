"""Grasp rows: saving simulation output, CSV import/export, filtering, and summaries.

Storage and permissions are handled by `DatasetService`; this service only
prepares rows (tagging who created them) and handles files on disk.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from model.dataset_service import DatasetService
from model.entities import DatasetInfo, GraspSummary, User
from model.exceptions import DatabaseError, ValidationError
from model.persistence.database import ActivityLogRepository, utc_now_iso


class GraspService:
    """High-level operations on grasp rows, always on behalf of a signed-in user."""

    def __init__(self, datasets: DatasetService, logs: ActivityLogRepository) -> None:
        self._datasets = datasets
        self._logs = logs

    @staticmethod
    def _tag(frame: pd.DataFrame, actor: User) -> pd.DataFrame:
        tagged = frame.copy()
        tagged["created_by"] = actor.username
        tagged["created_at"] = utc_now_iso()
        return tagged

    def _store(
        self,
        actor: User,
        rows: pd.DataFrame,
        dataset_id: str | None,
        new_name: str,
        action: str,
    ) -> DatasetInfo:
        if dataset_id:
            return self._datasets.append_rows(actor, dataset_id, rows, action=action)
        return self._datasets.create(
            actor, new_name, rows, action=action,
            details=f"Saved {len(rows)} grasp rows into new dataset '{new_name}'.",
        )

    def save_simulation_results(
        self,
        frame: pd.DataFrame,
        actor: User,
        dataset_id: str | None = None,
        new_name: str = "",
    ) -> DatasetInfo | None:
        """Store simulated rows in an editable dataset, or in a new one called `new_name`."""
        if frame is None or frame.empty:
            return None
        return self._store(actor, self._tag(frame, actor), dataset_id,
                           new_name or f"Simulation {utc_now_iso()}", "simulation_saved")

    def import_csv(self, source_path: str | Path, actor: User, dataset_id: str | None = None) -> DatasetInfo:
        """Read an external CSV and store it as a new dataset (named after the file) or append it."""
        src = Path(source_path)
        if not src.exists():
            raise ValidationError(f"File not found: {src}")
        try:
            frame = pd.read_csv(src)
        except Exception as exc:
            raise DatabaseError(f"Could not parse CSV '{src.name}': {exc}") from exc
        if frame.empty:
            raise ValidationError("The selected CSV file is empty.")
        if "success" not in frame.columns:
            raise ValidationError("The CSV needs a 'success' label column to be a grasp dataset.")
        return self._store(actor, self._tag(frame, actor), dataset_id, src.stem, "import_csv")

    def export_csv(
        self,
        frame: pd.DataFrame,
        destination: str | Path,
        actor: User,
        dataset_id: str = "",
    ) -> Path:
        if frame is None or frame.empty:
            raise ValidationError("There are no rows to export.")
        dest = Path(destination)
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(dest, index=False)
        except Exception as exc:
            raise DatabaseError(f"Could not export CSV to '{dest}': {exc}") from exc
        self._logs.log(actor.username, "export_csv", f"Exported {len(frame)} rows to '{dest.name}'.",
                       resource_type="dataset" if dataset_id else "", resource_id=dataset_id)
        return dest

    @staticmethod
    def filter_grasps(
        frame: pd.DataFrame,
        gripper: str | None = None,
        obj: str | None = None,
        outcome: str | None = None,
        reset_index: bool = True,
    ) -> pd.DataFrame:
        """Rows matching the filters ("All" or None = no filter). With reset_index=False the
        original row labels are kept, so callers can map selections back to the source rows."""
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
        return out.reset_index(drop=True) if reset_index else out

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
