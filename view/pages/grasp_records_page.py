"""Grasp records browser with dataset switching, filtering, and CSV import/export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PyQt6.QtCore import QAbstractTableModel, QModelIndex, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from model.entities import GraspSummary


class _DataFrameTableModel(QAbstractTableModel):
    """Virtual table model over a pandas DataFrame (renders only visible cells)."""

    def __init__(self, frame: pd.DataFrame | None = None) -> None:
        super().__init__()
        self._frame = frame if frame is not None else pd.DataFrame()

    def set_frame(self, frame: pd.DataFrame) -> None:
        self.beginResetModel()
        self._frame = frame
        self.endResetModel()

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: N802
        return 0 if parent.isValid() else len(self._frame)

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: N802
        return 0 if parent.isValid() else len(self._frame.columns)

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole):  # noqa: N802
        if not index.isValid() or role != Qt.ItemDataRole.DisplayRole:
            return None
        val = self._frame.iat[index.row(), index.column()]
        if pd.isna(val):
            return "—"
        if isinstance(val, (float, np.floating)):
            return f"{val:.4f}"
        return str(val)

    def headerData(self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole):  # noqa: N802
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if orientation == Qt.Orientation.Horizontal:
            return str(self._frame.columns[section])
        return str(section + 1)


class GraspRecordsPage(QWidget):
    """Displays grasp CSV records with filters and import/export actions."""

    dataset_changed = pyqtSignal(str)
    filter_changed = pyqtSignal(str, str, str)
    import_requested = pyqtSignal(str)
    export_requested = pyqtSignal(str)
    delete_own_requested = pyqtSignal()
    refresh_requested = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._block_signals = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(12)

        top = QHBoxLayout()
        title = QLabel("Grasp Records")
        title.setObjectName("pageTitle")
        top.addWidget(title)
        top.addStretch(1)

        import_btn = QPushButton("Import CSV…")
        import_btn.setAccessibleName("Import grasp records CSV")
        import_btn.setToolTip("Append grasp rows from an external CSV file into your stored grasps")
        import_btn.clicked.connect(self._on_import)
        export_btn = QPushButton("Export Filtered CSV…")
        export_btn.setAccessibleName("Export filtered grasp records")
        export_btn.setToolTip("Save the currently filtered rows to a CSV file")
        export_btn.clicked.connect(self._on_export)
        clear_btn = QPushButton("Delete My Generated Grasps")
        clear_btn.setObjectName("dangerButton")
        clear_btn.setAccessibleName("Delete your stored grasp records")
        clear_btn.setToolTip("Remove your simulated/imported rows from storage/grasps.csv")
        clear_btn.clicked.connect(self.delete_own_requested.emit)
        refresh_btn = QPushButton("Refresh")
        refresh_btn.setAccessibleName("Refresh grasp records")
        refresh_btn.setToolTip("Reload available CSV datasets and table rows")
        refresh_btn.clicked.connect(self.refresh_requested.emit)
        top.addWidget(import_btn)
        top.addWidget(export_btn)
        top.addWidget(clear_btn)
        top.addWidget(refresh_btn)
        layout.addLayout(top)

        bar = QFrame()
        bar.setObjectName("card")
        b_layout = QHBoxLayout(bar)
        b_layout.setContentsMargins(14, 10, 14, 10)
        b_layout.setSpacing(10)

        self._dataset_combo = QComboBox()
        self._dataset_combo.setMinimumWidth(240)
        self._dataset_combo.setAccessibleName("Select grasp dataset")
        self._dataset_combo.setToolTip("Choose which grasp CSV file to browse")
        self._dataset_combo.currentIndexChanged.connect(self._emit_dataset)

        self._gripper_combo = QComboBox()
        self._gripper_combo.addItem("All")
        self._gripper_combo.setAccessibleName("Filter by gripper")
        self._gripper_combo.setToolTip("Filter rows by robotic gripper")
        self._gripper_combo.currentTextChanged.connect(self._emit_filter)

        self._object_combo = QComboBox()
        self._object_combo.addItem("All")
        self._object_combo.setAccessibleName("Filter by object")
        self._object_combo.setToolTip("Filter rows by target object")
        self._object_combo.currentTextChanged.connect(self._emit_filter)

        self._outcome_combo = QComboBox()
        self._outcome_combo.addItems(["All", "Success", "Failure"])
        self._outcome_combo.setAccessibleName("Filter by grasp outcome")
        self._outcome_combo.setToolTip("Show all grasps, only successes, or only failures")
        self._outcome_combo.currentTextChanged.connect(self._emit_filter)

        b_layout.addWidget(QLabel("Dataset:"))
        b_layout.addWidget(self._dataset_combo)
        b_layout.addWidget(QLabel("Gripper:"))
        b_layout.addWidget(self._gripper_combo)
        b_layout.addWidget(QLabel("Object:"))
        b_layout.addWidget(self._object_combo)
        b_layout.addWidget(QLabel("Outcome:"))
        b_layout.addWidget(self._outcome_combo)
        b_layout.addStretch(1)
        layout.addWidget(bar)

        self._summary_label = QLabel("No records loaded.")
        layout.addWidget(self._summary_label)

        self._model = _DataFrameTableModel()
        self._table = QTableView()
        self._table.setModel(self._model)
        self._table.setAlternatingRowColors(True)
        self._table.horizontalHeader().setDefaultSectionSize(110)
        layout.addWidget(self._table, stretch=1)

    def set_datasets(self, paths: list[Path], selected: Path | None = None) -> None:
        self._block_signals = True
        self._dataset_combo.clear()
        selected_idx = 0
        for idx, path in enumerate(paths):
            self._dataset_combo.addItem(path.name, str(path))
            if selected is not None and path.resolve() == selected.resolve():
                selected_idx = idx
        if paths:
            self._dataset_combo.setCurrentIndex(selected_idx)
        self._block_signals = False

    def set_filter_options(self, grippers: tuple[str, ...], objects: tuple[str, ...]) -> None:
        self._block_signals = True
        self._gripper_combo.clear()
        self._gripper_combo.addItems(["All", *grippers])
        self._object_combo.clear()
        self._object_combo.addItems(["All", *objects])
        self._outcome_combo.setCurrentText("All")
        self._block_signals = False

    def set_table_data(self, frame: pd.DataFrame, summary: GraspSummary) -> None:
        self._summary_label.setText(
            f"Showing {summary.total} rows  |  "
            f"Successes: {summary.successes} ({summary.success_rate:.1%})  |  "
            f"Failures: {summary.failures}"
        )
        self._model.set_frame(frame)

    def current_dataset_path(self) -> str | None:
        data = self._dataset_combo.currentData()
        return str(data) if data else None

    def _emit_dataset(self) -> None:
        if self._block_signals:
            return
        path = self.current_dataset_path()
        if path:
            self.dataset_changed.emit(path)

    def _emit_filter(self) -> None:
        if self._block_signals:
            return
        self.filter_changed.emit(
            self._gripper_combo.currentText(),
            self._object_combo.currentText(),
            self._outcome_combo.currentText(),
        )

    def _on_import(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import Grasp CSV", "", "CSV Files (*.csv)")
        if path:
            self.import_requested.emit(path)

    def _on_export(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export Filtered Grasps", "grasps_export.csv", "CSV Files (*.csv)")
        if path:
            self.export_requested.emit(path)
