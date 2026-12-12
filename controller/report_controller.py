"""Controller for the Reports & Activity Log page."""

from __future__ import annotations

from typing import Callable

from PyQt6.QtCore import QObject

from model.entities import User
from model.exceptions import AppError
from model.report_service import ReportService
from view.main_window import MainWindow
from view.pages.reports_page import ReportsPage


class ReportController(QObject):
    """Populates summary reports, per-user saved reports, and activity logs."""

    def __init__(
        self,
        window: MainWindow,
        reports_page: ReportsPage,
        report_service: ReportService,
        get_user: Callable[[], User | None],
    ) -> None:
        super().__init__(window)
        self._window = window
        self._page = reports_page
        self._service = report_service
        self._get_user = get_user

        self._page.refresh_requested.connect(self.refresh)
        self._page.generate_save_requested.connect(self._generate_and_save)
        self._page.delete_report_requested.connect(self._delete_report)
        self._page.export_report_requested.connect(self._export_report)

    def refresh(self) -> None:
        user = self._get_user()
        if user is None:
            return
        try:
            text = self._service.build_summary_report(user)
            saved_reports = self._service.list_reports(user)
            logs = self._service.recent_activity(user)
        except AppError as exc:
            self._window.show_error(str(exc), "Report Error")
            return
        self._page.set_report_text(text)
        self._page.set_saved_reports(saved_reports)
        self._page.set_activity_log(logs)

    def _generate_and_save(self) -> None:
        user = self._get_user()
        if user is None:
            return
        try:
            saved = self._service.generate_and_save_report(user)
        except AppError as exc:
            self._window.show_error(str(exc), "Report Error")
            return
        self._window.show_info(f"Saved report '{saved['report_id']}'.")
        self.refresh()

    def _delete_report(self, report_id: str) -> None:
        user = self._get_user()
        if user is None:
            return
        if not self._window.confirm(f"Delete saved report '{report_id}'?", "Delete Report"):
            return
        try:
            self._service.delete_report(user, report_id)
        except AppError as exc:
            self._window.show_error(str(exc), "Delete Error")
            return
        self.refresh()

    def _export_report(self, text: str, dest_path: str) -> None:
        user = self._get_user()
        if user is None:
            return
        try:
            saved = self._service.export_report(text, dest_path, user)
        except AppError as exc:
            self._window.show_error(str(exc), "Export Error")
            return
        self._window.show_info(f"Report exported to:\n{saved}")
        self.refresh()
