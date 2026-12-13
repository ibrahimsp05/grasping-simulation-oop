"""Grasp records browser with dataset switching, filtering, and CSV import/export."""

from __future__ import annotations

import pandas as pd
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView,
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
from view.widgets.dataframe_model import DataFrameTableModel


class GraspRecordsPage(QWidget):
    """Displays one dataset's grasp rows with filters, import/export, and edit actions.

    Buttons are enabled from the access level the controller passes in; the Model
    layer still enforces every permission, so this is only a usability aid.
    """

    dataset_changed = pyqtSignal(str)
    filter_changed = pyqtSignal(str, str, str)
    import_requested = pyqtSignal(str)
    export_requested = pyqtSignal(str)
    delete_rows_requested = pyqtSignal(list)
    delete_dataset_requested = pyqtSignal(str)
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

        import_btn = QPushButton("Import CSV...")
        import_btn.setAccessibleName("Import grasp records CSV as a new dataset")
        import_btn.setToolTip("Create a new dataset you own from an external grasp CSV file")
        import_btn.clicked.connect(self._on_import)
        export_btn = QPushButton("Export Filtered CSV...")
        export_btn.setAccessibleName("Export filtered grasp records")
        export_btn.setToolTip("Save the currently filtered rows to a CSV file")
        export_btn.clicked.connect(self._on_export)
        self._delete_rows_btn = QPushButton("Delete Selected Rows")
        self._delete_rows_btn.setAccessibleName("Delete selected grasp rows")
        self._delete_rows_btn.setToolTip("Remove the selected rows from this dataset (needs 'Can edit' access)")
        self._delete_rows_btn.clicked.connect(self._on_delete_rows)
        self._delete_ds_btn = QPushButton("Delete Dataset")
        self._delete_ds_btn.setObjectName("dangerButton")
        self._delete_ds_btn.setAccessibleName("Delete this dataset")
        self._delete_ds_btn.setToolTip("Permanently delete this dataset and all of its shares (owner only)")
        self._delete_ds_btn.clicked.connect(self._on_delete_dataset)
        refresh_btn = QPushButton("Refresh")
        refresh_btn.setAccessibleName("Refresh grasp records")
        refresh_btn.setToolTip("Reload the datasets you can access and the table rows")
        refresh_btn.clicked.connect(self.refresh_requested.emit)
        for btn in (import_btn, export_btn, self._delete_rows_btn, self._delete_ds_btn, refresh_btn):
            top.addWidget(btn)
        layout.addLayout(top)

        bar = QFrame()
        bar.setObjectName("card")
        b_layout = QHBoxLayout(bar)
        b_layout.setContentsMargins(14, 10, 14, 10)
        b_layout.setSpacing(10)

        self._dataset_combo = QComboBox()
        self._dataset_combo.setMinimumWidth(260)
        self._dataset_combo.setAccessibleName("Select grasp dataset")
        self._dataset_combo.setToolTip("Choose which dataset to browse: your own, shared with you, or bundled")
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

        self._access_label = QLabel("")
        self._access_label.setAccessibleName("Your access to this dataset")
        self._access_label.setWordWrap(True)
        layout.addWidget(self._access_label)

        self._summary_label = QLabel("No records loaded.")
        layout.addWidget(self._summary_label)

        self._model = DataFrameTableModel()
        self._table = QTableView()
        self._table.setModel(self._model)
        self._table.setAlternatingRowColors(True)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._table.setAccessibleName("Grasp rows")
        self._table.horizontalHeader().setDefaultSectionSize(110)
        layout.addWidget(self._table, stretch=1)

        self.set_access("", can_edit=False, can_delete=False)

    def set_datasets(self, items: list[tuple[str, str]], selected_id: str | None = None) -> None:
        """`items` are (label, dataset_id) pairs."""
        self._block_signals = True
        self._dataset_combo.clear()
        selected_idx = 0
        for idx, (label, dataset_id) in enumerate(items):
            self._dataset_combo.addItem(label, dataset_id)
            if dataset_id == selected_id:
                selected_idx = idx
        if items:
            self._dataset_combo.setCurrentIndex(selected_idx)
        self._block_signals = False

    def set_access(self, text: str, can_edit: bool, can_delete: bool) -> None:
        self._access_label.setText(text)
        self._delete_rows_btn.setEnabled(can_edit)
        self._delete_ds_btn.setEnabled(can_delete)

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

    def current_dataset_id(self) -> str | None:
        data = self._dataset_combo.currentData()
        return str(data) if data else None

    def selected_rows(self) -> list[int]:
        """Displayed row numbers currently selected (the controller maps them to dataset rows)."""
        return sorted({index.row() for index in self._table.selectionModel().selectedRows()})

    def _emit_dataset(self) -> None:
        if self._block_signals:
            return
        dataset_id = self.current_dataset_id()
        if dataset_id:
            self.dataset_changed.emit(dataset_id)

    def _emit_filter(self) -> None:
        if self._block_signals:
            return
        self.filter_changed.emit(
            self._gripper_combo.currentText(),
            self._object_combo.currentText(),
            self._outcome_combo.currentText(),
        )

    def _on_delete_rows(self) -> None:
        self.delete_rows_requested.emit(self.selected_rows())

    def _on_delete_dataset(self) -> None:
        dataset_id = self.current_dataset_id()
        if dataset_id:
            self.delete_dataset_requested.emit(dataset_id)

    def _on_import(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import Grasp CSV", "", "CSV Files (*.csv)")
        if path:
            self.import_requested.emit(path)

    def _on_export(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export Filtered Grasps", "grasps_export.csv", "CSV Files (*.csv)")
        if path:
            self.export_requested.emit(path)
