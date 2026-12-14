"""Controller for the Audit Log page."""

from __future__ import annotations

from typing import Callable

import pandas as pd
from PyQt6.QtCore import QObject

from model.audit_service import AuditService
from model.entities import User
from model.exceptions import AppError
from view.main_window import MainWindow
from view.pages.audit_log_page import AuditLogPage


class AuditController(QObject):
    """Passes the page's filters to `AuditService` and shows the visible entries."""

    def __init__(
        self,
        window: MainWindow,
        page: AuditLogPage,
        audit: AuditService,
        get_user: Callable[[], User | None],
    ) -> None:
        super().__init__(window)
        self._window = window
        self._page = page
        self._audit = audit
        self._get_user = get_user
        self._shown = pd.DataFrame()

        page.refresh_requested.connect(self.refresh)
        page.filters_changed.connect(self._apply)
        page.export_requested.connect(self._export)

    def refresh(self) -> None:
        user = self._get_user()
        if user is None:
            return
        self._page.set_scope_text(
            "You are an administrator, so every user's actions are shown." if user.is_admin else
            "Showing your own actions, plus anything anyone did to datasets and models you own."
        )
        try:
            self._page.set_filter_options(self._audit.filter_options(user))
        except AppError as exc:
            self._window.show_error(str(exc), "Audit Log Error")
            return
        self._apply(self._page.filters())

    def _apply(self, filters: dict) -> None:
        user = self._get_user()
        if user is None:
            return
        try:
            self._shown = self._audit.query(user, **filters)
        except AppError as exc:
            self._window.show_error(str(exc), "Audit Filter Error")
            return
        self._page.set_entries(self._shown)

    def _export(self, dest_path: str) -> None:
        user = self._get_user()
        if user is None:
            return
        try:
            dest = self._audit.export_csv(user, self._shown, dest_path)
        except AppError as exc:
            self._window.show_error(str(exc), "Export Error")
            return
        self._window.show_info(f"Exported {len(self._shown)} audit entries to:\n{dest}")
