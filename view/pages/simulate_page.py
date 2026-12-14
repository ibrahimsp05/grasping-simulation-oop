"""PyBullet grasp simulation page."""

from __future__ import annotations

from matplotlib.figure import Figure
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)
from PyQt6.QtCore import Qt

from view.widgets.plot_canvas import PlotCanvas


class SimulatePage(QWidget):
    """Collects PyBullet simulation parameters, displays progress, and previews 3D grasps."""

    run_requested = pyqtSignal(dict)
    stop_requested = pyqtSignal()

    def __init__(self, grippers: list[str], objects: list[str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(14)

        title = QLabel("PyBullet Grasp Simulation")
        title.setObjectName("pageTitle")
        layout.addWidget(title)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left control card
        controls_card = QFrame()
        controls_card.setObjectName("card")
        controls_card.setMinimumWidth(330)
        c_layout = QVBoxLayout(controls_card)
        c_layout.setContentsMargins(18, 18, 18, 18)
        c_layout.setSpacing(12)

        sec = QLabel("Simulation Parameters")
        sec.setObjectName("sectionTitle")
        c_layout.addWidget(sec)

        form = QFormLayout()
        self._gripper = QComboBox()
        self._gripper.addItems(grippers)
        self._gripper.setAccessibleName("Gripper model")
        self._gripper.setToolTip("Robotic gripper URDF used to grasp the object")
        self._object = QComboBox()
        self._object.addItems(objects)
        self._object.setAccessibleName("Target object")
        self._object.setToolTip("Object spawned on the plane for grasping")

        self._n_grasps = QSpinBox()
        self._n_grasps.setRange(2, 2000)
        self._n_grasps.setSingleStep(2)
        self._n_grasps.setValue(20)
        self._n_grasps.setAccessibleName("Number of grasps to collect")
        self._n_grasps.setToolTip("Total grasp rows to collect (must be even when Balanced is enabled)")

        self._seed = QSpinBox()
        self._seed.setRange(0, 999_999)
        self._seed.setValue(42)
        self._seed.setAccessibleName("Random seed")
        self._seed.setToolTip("Seed for sphere pose sampling to make runs reproducible")

        self._balanced = QCheckBox("Balanced (50% success / 50% failure)")
        self._balanced.setChecked(True)
        self._balanced.setAccessibleName("Collect balanced dataset")
        self._balanced.setToolTip("Keep equal numbers of successful and failed grasps")

        self._gui = QCheckBox("Open PyBullet 3D viewer window")
        self._gui.setChecked(False)
        self._gui.setAccessibleName("Open PyBullet 3D viewer")
        self._gui.setToolTip("Show the live 3D PyBullet window (slower than headless mode)")

        form.addRow("Gripper:", self._gripper)
        form.addRow("Object:", self._object)
        form.addRow("Grasps to collect:", self._n_grasps)
        form.addRow("Random seed:", self._seed)
        self._target = QComboBox()
        self._target.setAccessibleName("Save results to dataset")
        self._target.setToolTip("Store the grasps in a new dataset, or add them to one you own or can edit")
        self._target.currentIndexChanged.connect(self._on_target_changed)
        self._new_name = QLineEdit()
        self._new_name.setPlaceholderText("e.g. robotiq cube run 1")
        self._new_name.setAccessibleName("Name for the new dataset")
        self._new_name.setToolTip("Name of the new dataset (leave empty for a dated default name)")

        form.addRow("", self._balanced)
        form.addRow("", self._gui)
        form.addRow("Save results to:", self._target)
        form.addRow("New dataset name:", self._new_name)
        c_layout.addLayout(form)
        self.set_target_datasets([])

        btn_row = QHBoxLayout()
        self._run_btn = QPushButton("Run Simulation")
        self._run_btn.setObjectName("primaryButton")
        self._run_btn.setAccessibleName("Start PyBullet simulation")
        self._run_btn.setToolTip("Start sampling and executing grasps in PyBullet")
        self._run_btn.clicked.connect(self._on_run)
        self._stop_btn = QPushButton("Stop")
        self._stop_btn.setObjectName("dangerButton")
        self._stop_btn.setAccessibleName("Stop running simulation")
        self._stop_btn.setToolTip("Cancel the simulation after the current grasp finishes")
        self._stop_btn.setEnabled(False)
        self._stop_btn.clicked.connect(self.stop_requested.emit)
        btn_row.addWidget(self._run_btn)
        btn_row.addWidget(self._stop_btn)
        c_layout.addLayout(btn_row)

        self._progress = QProgressBar()
        self._progress.setAccessibleName("Simulation progress")
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        c_layout.addWidget(self._progress)

        self._status = QLabel("Ready to run a simulation.")
        self._status.setWordWrap(True)
        c_layout.addWidget(self._status)
        c_layout.addStretch(1)

        # Right 3D plot preview
        plot_card = QFrame()
        plot_card.setObjectName("card")
        p_layout = QVBoxLayout(plot_card)
        p_layout.setContentsMargins(14, 14, 14, 14)
        p_title = QLabel("3D Grasp Configuration Preview")
        p_title.setObjectName("sectionTitle")
        p_layout.addWidget(p_title)
        self._canvas = PlotCanvas("Run a simulation to preview sampled grasp poses.")
        p_layout.addWidget(self._canvas, stretch=1)

        splitter.addWidget(controls_card)
        splitter.addWidget(plot_card)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        layout.addWidget(splitter, stretch=1)

    def _on_run(self) -> None:
        self.run_requested.emit({
            "gripper": self._gripper.currentText(),
            "object": self._object.currentText(),
            "n_grasps": int(self._n_grasps.value()),
            "balanced": self._balanced.isChecked(),
            "seed": int(self._seed.value()),
            "gui": self._gui.isChecked(),
            "dataset_id": self._target.currentData() or None,
            "dataset_name": self._new_name.text().strip(),
        })

    def set_target_datasets(self, items: list[tuple[str, str]]) -> None:
        """Editable datasets as (label, dataset_id); "New dataset" is always offered first."""
        current = self._target.currentData()
        self._target.blockSignals(True)
        self._target.clear()
        self._target.addItem("New dataset", "")
        for label, dataset_id in items:
            self._target.addItem(label, dataset_id)
        idx = self._target.findData(current) if current else 0
        self._target.setCurrentIndex(max(idx, 0))
        self._target.blockSignals(False)
        self._on_target_changed()

    def _on_target_changed(self) -> None:
        self._new_name.setEnabled(not self._target.currentData())

    def set_running(self, running: bool, message: str = "") -> None:
        self._run_btn.setEnabled(not running)
        self._stop_btn.setEnabled(running)
        self._gripper.setEnabled(not running)
        self._object.setEnabled(not running)
        self._n_grasps.setEnabled(not running)
        self._seed.setEnabled(not running)
        self._balanced.setEnabled(not running)
        self._gui.setEnabled(not running)
        self._target.setEnabled(not running)
        self._new_name.setEnabled(not running and not self._target.currentData())
        if running:
            self._progress.setValue(0)
        if message:
            self._status.setText(message)

    def set_progress(self, current: int, total: int, message: str) -> None:
        if total > 0:
            self._progress.setRange(0, total)
            self._progress.setValue(min(current, total))
        else:
            self._progress.setRange(0, 0)
        if message:
            self._status.setText(message)

    def set_result_summary(self, message: str, figure: Figure | None = None) -> None:
        self._status.setText(message)
        if figure is not None:
            self._canvas.set_figure(figure)

    def reset_session(self) -> None:
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._status.setText("Ready to run a simulation.")
        self._canvas.clear()
