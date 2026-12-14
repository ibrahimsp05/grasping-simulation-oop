"""Audit trail viewer with filters and CSV export."""

from __future__ import annotations

import pandas as pd
from PyQt6.QtCore import QDate, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDateEdit,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from view.widgets.dataframe_model import DataFrameTableModel

COLUMN_ORDER = ["timestamp", "username", "action", "resource_type", "resource_id", "outcome", "details"]
HEADERS = {
    "timestamp": "Time (UTC)",
    "username": "User",
    "action": "Action",
    "resource_type": "Resource",
    "resource_id": "Resource ID",
    "outcome": "Outcome",
    "details": "Details",
}
ALL = "All"


class AuditLogPage(QWidget):
    """Shows the audit entries the signed-in user may see. Filtering happens in the Model."""

    filters_changed = pyqtSignal(dict)
    export_requested = pyqtSignal(str)
    refresh_requested = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._block = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(12)

        top = QHBoxLayout()
        title = QLabel("Audit Log")
        title.setObjectName("pageTitle")
        export_btn = QPushButton("Export Shown Entries (.csv)...")
        export_btn.setAccessibleName("Export shown audit entries to CSV")
        export_btn.clicked.connect(self._on_export)
        refresh_btn = QPushButton("Refresh")
        refresh_btn.setAccessibleName("Refresh audit log")
        refresh_btn.clicked.connect(self.refresh_requested.emit)
        top.addWidget(title)
        top.addStretch(1)
        top.addWidget(export_btn)
        top.addWidget(refresh_btn)
        layout.addLayout(top)

        self._scope_label = QLabel("")
        self._scope_label.setWordWrap(True)
        layout.addWidget(self._scope_label)

        bar = QFrame()
        bar.setObjectName("card")
        grid = QGridLayout(bar)
        grid.setContentsMargins(14, 10, 14, 10)
        grid.setHorizontalSpacing(10)

        self._user = self._combo("Filter by user")
        self._action = self._combo("Filter by action")
        self._resource = self._combo("Filter by resource type")
        self._outcome = self._combo("Filter by outcome (ok or denied)")
        self._text = QLineEdit()
        self._text.setPlaceholderText("Search details or resource id...")
        self._text.setAccessibleName("Search audit details")
        self._text.returnPressed.connect(self._emit_filters)

        self._use_dates = QCheckBox("Between dates")
        self._use_dates.setAccessibleName("Limit to a date range")
        self._use_dates.toggled.connect(self._on_dates_toggled)
        today = QDate.currentDate()
        self._since = self._date_edit("From date", today.addDays(-30))
        self._until = self._date_edit("To date", today)

        apply_btn = QPushButton("Apply")
        apply_btn.setObjectName("primaryButton")
        apply_btn.setAccessibleName("Apply audit filters")
        apply_btn.clicked.connect(self._emit_filters)
        clear_btn = QPushButton("Clear Filters")
        clear_btn.setAccessibleName("Clear all audit filters")
        clear_btn.clicked.connect(self.clear_filters)

        for col, (label, widget) in enumerate(
            (("User:", self._user), ("Action:", self._action), ("Resource:", self._resource),
             ("Outcome:", self._outcome))
        ):
            grid.addWidget(QLabel(label), 0, col * 2)
            grid.addWidget(widget, 0, col * 2 + 1)
        grid.addWidget(QLabel("Search:"), 1, 0)
        grid.addWidget(self._text, 1, 1, 1, 3)
        grid.addWidget(self._use_dates, 1, 4)
        dates = QHBoxLayout()
        dates.addWidget(self._since)
        dates.addWidget(QLabel("to"))
        dates.addWidget(self._until)
        grid.addLayout(dates, 1, 5)
        grid.addWidget(apply_btn, 1, 6)
        grid.addWidget(clear_btn, 1, 7)
        layout.addWidget(bar)

        self._count_label = QLabel("")
        self._count_label.setAccessibleName("Number of audit entries shown")
        layout.addWidget(self._count_label)

        self._model = DataFrameTableModel(headers=HEADERS)
        self._table = QTableView()
        self._table.setModel(self._model)
        self._table.setAlternatingRowColors(True)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setAccessibleName("Audit entries, newest first")
        self._table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self._table, stretch=1)

        self.set_filter_options({})
        self._on_dates_toggled(False)

    def _combo(self, accessible_name: str) -> QComboBox:
        combo = QComboBox()
        combo.setAccessibleName(accessible_name)
        combo.setMinimumWidth(130)
        combo.currentIndexChanged.connect(self._emit_filters)
        return combo

    @staticmethod
    def _date_edit(accessible_name: str, value: QDate) -> QDateEdit:
        edit = QDateEdit(value)
        edit.setCalendarPopup(True)
        edit.setDisplayFormat("yyyy-MM-dd")
        edit.setAccessibleName(accessible_name)
        return edit

    # data in
    def set_scope_text(self, text: str) -> None:
        self._scope_label.setText(text)

    def set_filter_options(self, options: dict[str, list[str]]) -> None:
        self._block = True
        for key, combo in (("user", self._user), ("action", self._action),
                           ("resource_type", self._resource), ("outcome", self._outcome)):
            current = combo.currentText()
            combo.clear()
            combo.addItems([ALL, *options.get(key, [])])
            if combo.findText(current) >= 0:
                combo.setCurrentText(current)
        self._block = False

    def set_entries(self, frame: pd.DataFrame) -> None:
        shown = frame.reindex(columns=COLUMN_ORDER).copy() if not frame.empty else pd.DataFrame(columns=COLUMN_ORDER)
        if not shown.empty:
            # State the outcome in words (not colour) so it reads the same in every theme
            shown["outcome"] = shown["outcome"].map({"denied": "DENIED", "ok": "ok"}).fillna(shown["outcome"])
        denied = int((shown["outcome"] == "DENIED").sum()) if not shown.empty else 0
        self._count_label.setText(f"Showing {len(shown)} entries, newest first ({denied} denied attempts).")
        self._model.set_frame(shown.reset_index(drop=True))

    # filters out
    def filters(self) -> dict[str, str | None]:
        def pick(combo: QComboBox) -> str | None:
            return None if combo.currentText() in ("", ALL) else combo.currentText()

        use_dates = self._use_dates.isChecked()
        return {
            "user": pick(self._user),
            "action": pick(self._action),
            "resource_type": pick(self._resource),
            "outcome": pick(self._outcome),
            "text": self._text.text().strip() or None,
            "since": self._since.date().toString("yyyy-MM-dd") if use_dates else None,
            "until": self._until.date().toString("yyyy-MM-dd") if use_dates else None,
        }

    def clear_filters(self) -> None:
        self._block = True
        for combo in (self._user, self._action, self._resource, self._outcome):
            combo.setCurrentIndex(0)
        self._text.clear()
        self._use_dates.setChecked(False)
        self._block = False
        self._emit_filters()

    def _on_dates_toggled(self, checked: bool) -> None:
        self._since.setEnabled(checked)
        self._until.setEnabled(checked)

    def _emit_filters(self) -> None:
        if not self._block:
            self.filters_changed.emit(self.filters())

    def _on_export(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export Audit Log", "audit_log.csv", "CSV Files (*.csv)")
        if path:
            self.export_requested.emit(path)
