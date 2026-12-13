"""Report generation, per-user persistence, and activity-log querying service."""

from __future__ import annotations

import secrets
from pathlib import Path

import pandas as pd

from model.audit_service import AuditService
from model.dataset_service import DatasetService
from model.entities import User
from model.exceptions import DatabaseError, PermissionDeniedError, ValidationError
from model.grasp_service import GraspService
from model.model_service import ModelService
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
        datasets: DatasetService,
        models: ModelService,
        audit: AuditService,
        logs: ActivityLogRepository,
        users: UserRepository,
        reports: ReportRepository,
    ) -> None:
        self._datasets = datasets
        self._models = models
        self._audit = audit
        self._logs = logs
        self._users = users
        self._reports = reports

    def recent_activity(self, actor: User, limit: int = 200) -> pd.DataFrame:
        """Newest audit entries the actor may see (same visibility as the Audit Log page)."""
        return self._audit.query(actor, limit=limit)

    def build_summary_report(self, actor: User, dataset_id: str | None = None) -> str:
        if dataset_id:
            frame = self._datasets.load(actor, dataset_id, audit=False)
            source = self._datasets.get(actor, dataset_id)[0].name
        else:
            frame = self._datasets.combined_rows(actor)
            source = "All datasets you own"
        summary = GraspService.summarize(frame)
        accessible = self._datasets.list_accessible(actor)
        models = self._models.list_accessible(actor)
        logs = self.recent_activity(actor, limit=15)

        lines = [
            "Robotic Grasp Planner - Summary Report",
            f"Generated: {utc_now_iso()}",
            f"Created by: {actor.username} ({actor.role})",
            "=" * 56,
            "",
            "1. Dataset Summary",
            f"   Source:       {source}",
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

        lines.append(f"   Datasets you can access ({len(accessible)}):")
        for info, level in accessible[:15]:
            lines.append(f"     - {info.name} [{info.owner}, {level.label}]: {info.row_count} rows")
        lines.append("")

        lines.append(f"2. Models available to '{actor.username}' ({len(models)})")
        if not models:
            lines.append("   No saved models yet.")
        else:
            for rec, level in models[:10]:
                acc = f"{rec.test_accuracy:.1%}" if rec.test_accuracy is not None else "N/A"
                lines.append(f"   - {rec.label}: {rec.model_name} (test acc={acc}) [{rec.owner}, {level.label}]")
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

    def generate_and_save_report(self, actor: User, dataset_id: str | None = None) -> dict[str, str]:
        content = self.build_summary_report(actor, dataset_id)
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
