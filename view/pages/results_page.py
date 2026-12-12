"""Results, comprehensive evaluation plots, physics vs learned comparison, and model tracking."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from view.widgets.plot_canvas import PlotCanvas


class ResultsPage(QWidget):
    """Tabbed analytics dashboard covering core plots plus all 3 extra-mark features."""

    refresh_plots_requested = pyqtSignal()
    model_selected = pyqtSignal(str)
    learning_tab_opened = pyqtSignal()
    generalisation_requested = pyqtSignal(str, str)
    physics_compare_requested = pyqtSignal()

    def __init__(self, model_names: list[str] | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._block_model_signal = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(12)

        top = QHBoxLayout()
        title = QLabel("Results, Plots & Evaluation")
        title.setObjectName("pageTitle")
        self._model_combo = QComboBox()
        self._model_combo.setMinimumWidth(240)
        self._model_combo.setAccessibleName("Active model for evaluation plots")
        self._model_combo.setToolTip("Select which saved or newly trained model to inspect")
        self._model_combo.currentIndexChanged.connect(self._on_model_changed)
        refresh_btn = QPushButton("Refresh Plots")
        refresh_btn.setAccessibleName("Refresh evaluation plots")
        refresh_btn.setToolTip("Recompute evaluation figures for the active model")
        refresh_btn.clicked.connect(self.refresh_plots_requested.emit)
        top.addWidget(title)
        top.addStretch(1)
        top.addWidget(QLabel("Active model:"))
        top.addWidget(self._model_combo)
        top.addWidget(refresh_btn)
        layout.addLayout(top)

        self._tabs = QTabWidget()

        self._grasp_canvas = PlotCanvas("No grasp dataset loaded.")
        self._confusion_canvas = PlotCanvas("Train a model on the Train & Models page to view its confusion matrix.")
        self._roc_canvas = PlotCanvas("Train a model to view ROC & Precision-Recall curves.")
        self._cal_canvas = PlotCanvas("Train a model to view the probability calibration curve.")
        self._learning_canvas = PlotCanvas("Train a model to view the learning curve (accuracy vs dataset size).")

        self._tabs.addTab(self._grasp_canvas, "3D Grasp Configurations")
        self._tabs.addTab(self._confusion_canvas, "Confusion Matrix")
        self._tabs.addTab(self._roc_canvas, "ROC & PR Curves")
        self._tabs.addTab(self._cal_canvas, "Calibration")
        self._tabs.addTab(self._learning_canvas, "Learning Curve")
        self._tabs.currentChanged.connect(self._on_tab_changed)

        # Bonus 1: Generalisation test tab
        gen_tab = QWidget()
        gen_layout = QVBoxLayout(gen_tab)
        gen_bar = QHBoxLayout()
        self._holdout_combo = QComboBox()
        self._holdout_combo.addItems(["object", "gripper"])
        self._holdout_combo.setAccessibleName("Generalisation hold-out dimension")
        self._holdout_combo.setToolTip("Hold out one object or one gripper at a time to test transfer to unseen setups")
        self._gen_model_combo = QComboBox()
        choices = list(model_names or ["svm_rbf", "logistic_regression", "random_forest", "knn", "mlp"])
        self._gen_model_combo.addItems([*choices, "All models (slow)"])
        if "svm_rbf" in choices:
            self._gen_model_combo.setCurrentText("svm_rbf")
        self._gen_model_combo.setAccessibleName("Generalisation test classifier")
        self._gen_model_combo.setToolTip("Classifier to evaluate in the leave-one-out generalisation test")
        self._gen_btn = QPushButton("Run Generalisation Test")
        self._gen_btn.setObjectName("primaryButton")
        self._gen_btn.setAccessibleName("Run generalisation test")
        self._gen_btn.setToolTip("Train on seen objects/grippers and measure balanced accuracy on the unseen one")
        self._gen_btn.clicked.connect(
            lambda: self.generalisation_requested.emit(
                self._holdout_combo.currentText(),
                self._gen_model_combo.currentText(),
            )
        )
        gen_bar.addWidget(QLabel("Hold out by:"))
        gen_bar.addWidget(self._holdout_combo)
        gen_bar.addWidget(QLabel("Model:"))
        gen_bar.addWidget(self._gen_model_combo)
        gen_bar.addWidget(self._gen_btn)
        self._gen_status = QLabel("Train on one object or gripper and test on the unseen one.")
        self._gen_status.setWordWrap(True)
        gen_bar.addWidget(self._gen_status, stretch=1)
        gen_layout.addLayout(gen_bar)

        self._gen_table = QTableWidget()
        self._gen_table.setAlternatingRowColors(True)
        self._gen_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._gen_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self._gen_table.horizontalHeader().setStretchLastSection(True)
        gen_layout.addWidget(self._gen_table, stretch=1)
        self._tabs.addTab(gen_tab, "Generalisation Test")

        # Bonus 2: Physics-based vs Learned vs Hybrid scoring tab
        phys_tab = QWidget()
        phys_layout = QVBoxLayout(phys_tab)
        phys_bar = QHBoxLayout()
        self._phys_btn = QPushButton("Compare Analytic vs Learned vs Hybrid")
        self._phys_btn.setObjectName("primaryButton")
        self._phys_btn.setAccessibleName("Run physics versus learned scorer comparison")
        self._phys_btn.setToolTip("Compare Ferrari-Canny/antipodal physics scoring, your ML model, and a hybrid blend")
        self._phys_btn.clicked.connect(self.physics_compare_requested.emit)
        self._phys_status = QLabel("Train a model first, then compare physics-based scoring against it.")
        phys_bar.addWidget(self._phys_btn)
        phys_bar.addWidget(self._phys_status, stretch=1)
        phys_layout.addLayout(phys_bar)

        self._phys_table = QTableWidget()
        self._phys_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._phys_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self._phys_table.horizontalHeader().setStretchLastSection(True)
        phys_layout.addWidget(self._phys_table, stretch=1)
        self._tabs.addTab(phys_tab, "Physics vs Learned vs Hybrid")

        # Bonus 3: Compare saved experiment runs side by side
        comp_tab = QWidget()
        comp_layout = QVBoxLayout(comp_tab)
        self._comp_table = QTableWidget()
        self._comp_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._comp_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        comp_layout.addWidget(self._comp_table)
        self._tabs.addTab(comp_tab, "Compare Saved Models")

        layout.addWidget(self._tabs, stretch=1)

    def set_available_models(self, items: list[tuple[str, str]], selected_id: str | None = None) -> None:
        self._block_model_signal = True
        self._model_combo.clear()
        selected_idx = 0
        for idx, (label, record_id) in enumerate(items):
            self._model_combo.addItem(label, record_id)
            if selected_id is not None and record_id == selected_id:
                selected_idx = idx
        if items:
            self._model_combo.setCurrentIndex(selected_idx)
        self._block_model_signal = False

    def is_learning_tab_active(self) -> bool:
        return self._tabs.currentWidget() is self._learning_canvas

    def _on_tab_changed(self, _index: int) -> None:
        if self.is_learning_tab_active():
            self.learning_tab_opened.emit()

    def _on_model_changed(self) -> None:
        if self._block_model_signal:
            return
        data = self._model_combo.currentData()
        if data:
            self.model_selected.emit(str(data))

    def set_grasp_figure(self, fig: Figure) -> None:
        self._grasp_canvas.set_figure(fig)

    def set_confusion_figure(self, fig: Figure) -> None:
        self._confusion_canvas.set_figure(fig)

    def set_roc_figure(self, fig: Figure) -> None:
        self._roc_canvas.set_figure(fig)

    def set_calibration_figure(self, fig: Figure) -> None:
        self._cal_canvas.set_figure(fig)

    def set_learning_figure(self, fig: Figure) -> None:
        self._learning_canvas.set_figure(fig)

    def clear_grasp_plot(self, message: str | None = None) -> None:
        self._grasp_canvas.clear(show_placeholder=True, message=message)

    def clear_model_plots(self, message: str | None = None) -> None:
        self._confusion_canvas.clear(show_placeholder=True, message=message)
        self._roc_canvas.clear(show_placeholder=True, message=message)
        self._cal_canvas.clear(show_placeholder=True, message=message)
        self._learning_canvas.clear(show_placeholder=True, message=message)

    def clear_learning_plot(self, message: str | None = None) -> None:
        self._learning_canvas.clear(show_placeholder=True, message=message)

    def reset_session(self) -> None:
        self.set_available_models([], None)
        self.clear_grasp_plot()
        self.clear_model_plots()
        self._gen_btn.setEnabled(True)
        self._gen_status.setText("Train on one object or gripper and test on the unseen one.")
        self._gen_table.clear()
        self._gen_table.setRowCount(0)
        self._gen_table.setColumnCount(0)
        self._phys_btn.setEnabled(True)
        self._phys_status.setText("Train a model first, then compare physics-based scoring against it.")
        self._phys_table.clear()
        self._phys_table.setRowCount(0)
        self._phys_table.setColumnCount(0)
        self._comp_table.clear()
        self._comp_table.setRowCount(0)
        self._comp_table.setColumnCount(0)

    def set_generalisation_busy(self, busy: bool, status: str = "") -> None:
        self._gen_btn.setEnabled(not busy)
        if status:
            self._gen_status.setText(status)

    def set_generalisation_table(self, frame: pd.DataFrame) -> None:
        header_map = {
            "held_out": "Held Out",
            "trained_on": "Trained On",
            "best_model": "Best Model",
            "cv_accuracy_seen": "Seen CV Acc",
            "balanced_accuracy_unseen": "Unseen Bal. Acc",
            "cv_accuracy_if_trained_on_it": "Own-Data CV Acc",
            "n_train": "Train Rows",
            "n_unseen": "Unseen Rows",
        }
        pct_cols = {"cv_accuracy_seen", "balanced_accuracy_unseen", "cv_accuracy_if_trained_on_it"}
        display = frame.copy()
        for col in pct_cols:
            if col in display.columns:
                display[col] = display[col].map(lambda v: "-" if pd.isna(v) else f"{float(v):.1%}")
        display = display.rename(columns=header_map)
        self._populate_table(self._gen_table, display)

    def set_physics_busy(self, busy: bool, status: str = "") -> None:
        self._phys_btn.setEnabled(not busy)
        if status:
            self._phys_status.setText(status)

    def set_physics_table(self, frame: pd.DataFrame) -> None:
        self._populate_table(self._phys_table, frame)

    def set_comparison_table(self, frame: pd.DataFrame) -> None:
        self._populate_table(self._comp_table, frame)

    @staticmethod
    def _populate_table(table: QTableWidget, frame: pd.DataFrame) -> None:
        table.clear()
        table.setRowCount(len(frame))
        table.setColumnCount(len(frame.columns))
        table.setHorizontalHeaderLabels([str(c) for c in frame.columns])
        for r_idx, (_, row) in enumerate(frame.iterrows()):
            for c_idx, val in enumerate(row):
                if pd.isna(val):
                    text = "-"
                elif isinstance(val, (float, np.floating)):
                    text = f"{val:.4f}"
                else:
                    text = str(val)
                table.setItem(r_idx, c_idx, QTableWidgetItem(text))
