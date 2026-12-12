"""Report generation, per-user persistence, and activity-log querying service."""

from __future__ import annotations

import secrets
from pathlib import Path

import pandas as pd

from model.entities import User
from model.exceptions import DatabaseError, PermissionDeniedError, ValidationError
from model.grasp_service import GraspService
from model.ml import FileModelStore
from model.persistence.database import (
    ActivityLogRepository,
    ReportRepository,
    UserRepository,
    utc_now_iso,
)


class ReportService:
    """Builds, persists per user, lists, deletes, and exports summary reports."""

    def __init__(
        self,
        grasps: GraspService,
        logs: ActivityLogRepository,
        users: UserRepository,
        reports: ReportRepository,
        model_store: FileModelStore,
    ) -> None:
        self._grasps = grasps
        self._logs = logs
        self._users = users
        self._reports = reports
        self._model_store = model_store

    def recent_activity(self, actor: User, limit: int = 200) -> pd.DataFrame:
        username = None if actor.is_admin else actor.username
        return self._logs.list_recent(username=username, limit=limit)

    def build_summary_report(self, actor: User, dataset_path: Path | None = None) -> str:
        frame = self._grasps.load_dataset(dataset_path, actor=actor)
        summary = self._grasps.summarize(frame)
        records = self._model_store.list_for(actor.username)
        logs = self.recent_activity(actor, limit=15)

        lines = [
            "Robotic Grasp Planner - Summary Report",
            f"Generated: {utc_now_iso()}",
            f"Created by: {actor.username} ({actor.role})",
            "=" * 56,
            "",
            "1. Dataset Summary",
            f"   Source:       {dataset_path or 'Default dataset'}",
            f"   Total rows:   {summary.total}",
            f"   Successes:    {summary.successes} ({summary.success_rate:.1%})",
            f"   Failures:     {summary.failures}",
            f"   Grippers:     {', '.join(summary.grippers) or 'N/A'}",
            f"   Objects:      {', '.join(summary.objects) or 'N/A'}",
            "",
        ]

        if not frame.empty and {"gripper", "object", "success"}.issubset(frame.columns):
            lines.append("   Breakdown by Gripper x Object:")
            grouped = frame.groupby(["gripper", "object"])["success"].agg(["count", "mean"])
            for (g, o), row in grouped.iterrows():
                lines.append(f"     - {g} / {o}: {int(row['count'])} grasps, {row['mean']:.1%} success")
            lines.append("")

        lines.append(f"2. Saved Models for '{actor.username}' ({len(records)})")
        if not records:
            lines.append("   No saved models yet.")
        else:
            for rec in records[:10]:
                acc = f"{rec.test_accuracy:.1%}" if rec.test_accuracy is not None else "N/A"
                lines.append(f"   - {rec.record_id}: {rec.model_name} (test acc={acc})")
        lines.append("")

        if actor.is_admin:
            all_users = self._users.list_all()
            active_count = sum(1 for u in all_users if u.active)
            lines.append(f"3. Registered Users: {len(all_users)} total ({active_count} active)")
            lines.append("")

        lines.append(f"4. Recent Activity ({len(logs)} shown)")
        if logs.empty:
            lines.append("   No activity logged yet.")
        else:
            for _, row in logs.iterrows():
                lines.append(f"   [{row['timestamp']}] {row['username']} - {row['action']}: {row['details']}")

        return "\n".join(lines)

    def generate_and_save_report(self, actor: User, dataset_path: Path | None = None) -> dict[str, str]:
        content = self.build_summary_report(actor, dataset_path)
        report_id = f"rep_{secrets.token_hex(4)}"
        title = f"Summary Report ({actor.username})"
        saved = self._reports.add(report_id, actor.username, title, content)
        self._logs.log(actor.username, "generate_report", f"Saved report '{report_id}'.")
        return saved

    def list_reports(self, actor: User) -> pd.DataFrame:
        username = None if actor.is_admin else actor.username
        return self._reports.list_for(username=username)

    def delete_report(self, actor: User, report_id: str) -> None:
        record = self._reports.find(report_id)
        if record is None:
            raise ValidationError(f"Report '{report_id}' not found.")
        if not actor.is_admin and record["created_by"].lower() != actor.username.lower():
            raise PermissionDeniedError("You can only delete your own reports.")
        self._reports.delete(report_id)
        self._logs.log(actor.username, "delete_report", f"Deleted report '{report_id}'.")

    def export_report(self, text: str, destination: str | Path, actor: User) -> Path:
        dest = Path(destination)
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(text, encoding="utf-8")
        except Exception as exc:
            raise DatabaseError(f"Could not export report to '{dest}': {exc}") from exc
        self._logs.log(actor.username, "export_report", f"Exported summary report to '{dest.name}'.")
        return dest
