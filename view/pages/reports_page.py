"""Summary reports (per-user persisted); the full activity history lives on the Audit Log page."""

from __future__ import annotations

import pandas as pd
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)


class ReportsPage(QWidget):
    """Generates, saves, views, deletes, and exports per-user reports."""

    refresh_requested = pyqtSignal()
    open_audit_requested = pyqtSignal()
    generate_save_requested = pyqtSignal()
    delete_report_requested = pyqtSignal(str)
    export_report_requested = pyqtSignal(str, str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._reports_frame: pd.DataFrame = pd.DataFrame()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(12)

        top = QHBoxLayout()
        title = QLabel("Reports")
        title.setObjectName("pageTitle")
        gen_btn = QPushButton("Generate && Save Report")
        gen_btn.setObjectName("primaryButton")
        gen_btn.setAccessibleName("Generate and save summary report")
        gen_btn.setToolTip("Create a snapshot summary report of datasets, models, and activity and save it to your account")
        gen_btn.clicked.connect(self.generate_save_requested.emit)
        self._del_btn = QPushButton("Delete Selected Report")
        self._del_btn.setObjectName("dangerButton")
        self._del_btn.setAccessibleName("Delete selected saved report")
        self._del_btn.setToolTip("Permanently delete the selected saved report")
        self._del_btn.setEnabled(False)
        self._del_btn.clicked.connect(self._on_delete)
        export_btn = QPushButton("Export Report (.txt)...")
        export_btn.setAccessibleName("Export report to text file")
        export_btn.setToolTip("Save the currently displayed report to a plain-text file")
        export_btn.clicked.connect(self._on_export)
        audit_btn = QPushButton("Open Audit Log")
        audit_btn.setAccessibleName("Open the audit log page")
        audit_btn.setToolTip("See and filter every recorded action, including sharing and merges")
        audit_btn.clicked.connect(self.open_audit_requested.emit)
        refresh_btn = QPushButton("Refresh")
        refresh_btn.setAccessibleName("Refresh reports")
        refresh_btn.setToolTip("Reload saved reports and rebuild the live summary")
        refresh_btn.clicked.connect(self.refresh_requested.emit)
        top.addWidget(title)
        top.addStretch(1)
        top.addWidget(gen_btn)
        top.addWidget(self._del_btn)
        top.addWidget(export_btn)
        top.addWidget(audit_btn)
        top.addWidget(refresh_btn)
        layout.addLayout(top)

        # Saved reports list + report viewer
        upper = QSplitter(Qt.Orientation.Horizontal)
        self._reports_table = QTableWidget(0, 3)
        self._reports_table.setHorizontalHeaderLabels(["Report ID", "Created By", "Created At"])
        self._reports_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._reports_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._reports_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self._reports_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._reports_table.itemSelectionChanged.connect(self._on_report_selected)
        upper.addWidget(self._reports_table)

        self._report_text = QTextEdit()
        self._report_text.setReadOnly(True)
        upper.addWidget(self._report_text)
        upper.setStretchFactor(0, 0)
        upper.setStretchFactor(1, 1)
        layout.addWidget(upper, stretch=1)

    def set_report_text(self, text: str) -> None:
        self._report_text.setPlainText(text)

    def set_saved_reports(self, frame: pd.DataFrame) -> None:
        self._reports_frame = frame.reset_index(drop=True)
        self._reports_table.setRowCount(len(self._reports_frame))
        for r_idx, (_, row) in enumerate(self._reports_frame.iterrows()):
            self._reports_table.setItem(r_idx, 0, QTableWidgetItem(str(row.get("report_id", ""))))
            self._reports_table.setItem(r_idx, 1, QTableWidgetItem(str(row.get("created_by", ""))))
            self._reports_table.setItem(r_idx, 2, QTableWidgetItem(str(row.get("created_at", ""))))
        self._reports_table.clearSelection()
        self._del_btn.setEnabled(False)

    def _on_report_selected(self) -> None:
        row = self._reports_table.currentRow()
        has_sel = 0 <= row < len(self._reports_frame)
        self._del_btn.setEnabled(has_sel)
        if has_sel:
            self._report_text.setPlainText(str(self._reports_frame.iloc[row]["content"]))

    def _on_delete(self) -> None:
        row = self._reports_table.currentRow()
        if 0 <= row < len(self._reports_frame):
            report_id = str(self._reports_frame.iloc[row]["report_id"])
            self.delete_report_requested.emit(report_id)

    def _on_export(self) -> None:
        text = self._report_text.toPlainText()
        if not text.strip():
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Summary Report", "grasp_report.txt", "Text Files (*.txt)")
        if path:
            self.export_report_requested.emit(text, path)
