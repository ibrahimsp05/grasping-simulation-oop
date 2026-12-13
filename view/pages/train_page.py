"""ML classifier training, saved (own and shared) model management, and live simulator testing."""

from __future__ import annotations

import pandas as pd
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)


class TrainPage(QWidget):
    """Provides ML training controls, saved model table, and live PyBullet testing."""

    train_requested = pyqtSignal(dict)
    save_model_requested = pyqtSignal()
    delete_model_requested = pyqtSignal(str)
    reproduce_model_requested = pyqtSignal(str)
    evaluate_sim_requested = pyqtSignal(dict)
    refresh_requested = pyqtSignal()

    def __init__(
        self,
        model_names: list[str],
        feature_sets: list[str],
        grippers: list[str],
        objects: list[str],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._record_ids: list[str] = []
        self._record_owned: list[bool] = []
        self._busy: bool = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(14)

        top = QHBoxLayout()
        title = QLabel("Train Classifier & Saved Models")
        title.setObjectName("pageTitle")
        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self.refresh_requested.emit)
        top.addWidget(title)
        top.addStretch(1)
        top.addWidget(refresh_btn)
        layout.addLayout(top)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left: training form + output
        train_card = QFrame()
        train_card.setObjectName("card")
        train_card.setMinimumWidth(360)
        t_layout = QVBoxLayout(train_card)
        t_layout.setContentsMargins(16, 16, 16, 16)
        t_layout.setSpacing(10)

        t_title = QLabel("1. Train Grasp Success Classifier")
        t_title.setObjectName("sectionTitle")
        t_layout.addWidget(t_title)

        form = QFormLayout()
        self._dataset_combo = QComboBox()
        self._dataset_combo.setAccessibleName("Training dataset")
        self._dataset_combo.setToolTip("Dataset (your own, shared with you, or bundled) used to train and validate")
        self._model_combo = QComboBox()
        self._model_combo.addItems(model_names)
        if "svm_rbf" in model_names:
            self._model_combo.setCurrentText("svm_rbf")
        self._model_combo.setAccessibleName("Classifier algorithm")
        self._model_combo.setToolTip("Scikit-learn classifier tuned automatically via grid search")

        self._feature_combo = QComboBox()
        self._feature_combo.addItems(feature_sets)
        self._feature_combo.setAccessibleName("Feature set")
        self._feature_combo.setToolTip(
            "Input features: pose_6d (6D Euler), pose_quat (7D quaternion), "
            "pose_6d+pair (+gripper/object), or pose_6d+pair+contacts (post-close contacts)"
        )

        self._per_pair = QCheckBox("Train one model per (gripper, object) pair")
        self._per_pair.setChecked(True)
        self._per_pair.setAccessibleName("Per-pair model mode")
        self._per_pair.setToolTip("Fit a separate classifier for each gripper/object combination")

        self._seed = QSpinBox()
        self._seed.setRange(0, 999_999)
        self._seed.setValue(0)
        self._seed.setAccessibleName("Training random seed")
        self._seed.setToolTip("Random seed for dataset balancing, 80/20 split, and cross-validation")

        self._cv_folds = QSpinBox()
        self._cv_folds.setRange(2, 10)
        self._cv_folds.setValue(5)
        self._cv_folds.setAccessibleName("Cross-validation folds")
        self._cv_folds.setToolTip("Number of stratified k-fold splits used during hyperparameter search")

        form.addRow("Dataset:", self._dataset_combo)
        form.addRow("Model:", self._model_combo)
        form.addRow("Feature set:", self._feature_combo)
        form.addRow("Seed:", self._seed)
        form.addRow("CV folds:", self._cv_folds)
        form.addRow("", self._per_pair)
        t_layout.addLayout(form)

        t_btns = QHBoxLayout()
        self._train_btn = QPushButton("Train Model")
        self._train_btn.setObjectName("primaryButton")
        self._train_btn.setAccessibleName("Train classifier")
        self._train_btn.setToolTip("Train and evaluate a classifier with the selected settings")
        self._train_btn.clicked.connect(self._on_train)
        self._save_btn = QPushButton("Save Trained Model")
        self._save_btn.setAccessibleName("Save trained model")
        self._save_btn.setToolTip("Persist the newly trained model to your personal model store")
        self._save_btn.setEnabled(False)
        self._save_btn.clicked.connect(self.save_model_requested.emit)
        t_btns.addWidget(self._train_btn)
        t_btns.addWidget(self._save_btn)
        t_layout.addLayout(t_btns)

        self._train_output = QTextEdit()
        self._train_output.setReadOnly(True)
        self._train_output.setPlaceholderText("Training metrics will appear here...")
        t_layout.addWidget(self._train_output, stretch=1)

        # Right: saved models + live simulator test
        right_widget = QWidget()
        r_layout = QVBoxLayout(right_widget)
        r_layout.setContentsMargins(0, 0, 0, 0)
        r_layout.setSpacing(12)

        models_card = QFrame()
        models_card.setObjectName("card")
        m_layout = QVBoxLayout(models_card)
        m_layout.setContentsMargins(16, 16, 16, 16)
        m_title = QLabel("2. Saved Models (yours and shared with you)")
        m_title.setObjectName("sectionTitle")
        m_layout.addWidget(m_title)

        self._models_table = QTableWidget(0, 7)
        self._models_table.setHorizontalHeaderLabels(
            ["Name", "Model", "Features", "CV Acc", "Test Acc", "Owner", "Your Access"]
        )
        self._models_table.setAccessibleName("Saved models you can use")
        self._models_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._models_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._models_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self._models_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._models_table.itemSelectionChanged.connect(self._update_model_buttons)
        m_layout.addWidget(self._models_table, stretch=1)

        m_btns = QHBoxLayout()
        self._reproduce_btn = QPushButton("Reproduce Selected")
        self._reproduce_btn.setAccessibleName("Reproduce selected model")
        self._reproduce_btn.setToolTip("Re-train the selected model with its saved settings to verify reproducibility")
        self._reproduce_btn.clicked.connect(self._on_reproduce)
        self._delete_btn = QPushButton("Delete Selected")
        self._delete_btn.setObjectName("dangerButton")
        self._delete_btn.setAccessibleName("Delete selected saved model")
        self._delete_btn.setToolTip("Permanently remove the selected model (only its owner can do this)")
        self._delete_btn.clicked.connect(self._on_delete)
        m_btns.addWidget(self._reproduce_btn)
        m_btns.addWidget(self._delete_btn)
        m_btns.addStretch(1)
        m_layout.addLayout(m_btns)
        self._update_model_buttons()
        r_layout.addWidget(models_card, stretch=1)

        # Live simulator test card
        eval_card = QFrame()
        eval_card.setObjectName("card")
        e_layout = QVBoxLayout(eval_card)
        e_layout.setContentsMargins(16, 14, 16, 14)
        e_title = QLabel("3. Live Simulator Testing (Unseen Grasps)")
        e_title.setObjectName("sectionTitle")
        e_layout.addWidget(e_title)

        e_row = QHBoxLayout()
        self._eval_gripper = QComboBox()
        self._eval_gripper.addItems(grippers)
        self._eval_gripper.setAccessibleName("Live test gripper")
        self._eval_gripper.setToolTip("Gripper used for unseen PyBullet test grasps")
        self._eval_object = QComboBox()
        self._eval_object.addItems(objects)
        self._eval_object.setAccessibleName("Live test object")
        self._eval_object.setToolTip("Object used for unseen PyBullet test grasps")
        self._eval_n = QSpinBox()
        self._eval_n.setRange(2, 100)
        self._eval_n.setValue(10)
        self._eval_n.setAccessibleName("Number of unseen test grasps")
        self._eval_n.setToolTip("Number of unseen grasps to predict and execute in PyBullet (brief requires >= 10)")
        self._eval_btn = QPushButton("Test Model in PyBullet")
        self._eval_btn.setObjectName("primaryButton")
        self._eval_btn.setAccessibleName("Test model in PyBullet simulator")
        self._eval_btn.setToolTip("Predict success on unseen grasps and verify predictions in PyBullet")
        self._eval_btn.clicked.connect(self._on_eval)

        e_row.addWidget(QLabel("Gripper:"))
        e_row.addWidget(self._eval_gripper)
        e_row.addWidget(QLabel("Object:"))
        e_row.addWidget(self._eval_object)
        e_row.addWidget(QLabel("Grasps:"))
        e_row.addWidget(self._eval_n)
        e_row.addWidget(self._eval_btn)
        e_layout.addLayout(e_row)

        self._eval_status = QLabel("Select a saved model (or train one) and click Test Model in PyBullet.")
        self._eval_status.setWordWrap(True)
        e_layout.addWidget(self._eval_status)
        r_layout.addWidget(eval_card)

        splitter.addWidget(train_card)
        splitter.addWidget(right_widget)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        layout.addWidget(splitter, stretch=1)

    def set_datasets(self, items: list[tuple[str, str]]) -> None:
        """`items` are (label, dataset_id) pairs."""
        current = self.current_dataset_id()
        self._dataset_combo.clear()
        for label, dataset_id in items:
            self._dataset_combo.addItem(label, dataset_id)
        idx = self._dataset_combo.findData(current) if current else -1
        if idx >= 0:
            self._dataset_combo.setCurrentIndex(idx)

    def current_dataset_id(self) -> str | None:
        data = self._dataset_combo.currentData()
        return str(data) if data else None

    def set_saved_models(self, table: pd.DataFrame) -> None:
        """One row per model; needs columns id, name, model, features, cv_accuracy,
        test_accuracy, owner, access and owned (bool: may the user delete it)."""
        self._record_ids = []
        self._record_owned = []
        self._models_table.setRowCount(len(table))
        for r_idx, (_, row) in enumerate(table.iterrows()):
            self._record_ids.append(str(row["id"]))
            self._record_owned.append(bool(row["owned"]))
            cv_val = f"{row['cv_accuracy']:.1%}" if pd.notna(row["cv_accuracy"]) else "-"
            test_val = f"{row['test_accuracy']:.1%}" if pd.notna(row["test_accuracy"]) else "-"
            cells = [row["name"], row["model"], row["features"], cv_val, test_val, row["owner"], row["access"]]
            for c_idx, value in enumerate(cells):
                self._models_table.setItem(r_idx, c_idx, QTableWidgetItem(str(value)))
        self._models_table.clearSelection()
        self._update_model_buttons()

    def _update_model_buttons(self) -> None:
        row = self._models_table.currentRow()
        has_sel = self.selected_record_id() is not None
        owned = has_sel and self._record_owned[row]
        self._reproduce_btn.setEnabled(has_sel and not self._busy)
        self._delete_btn.setEnabled(owned and not self._busy)

    def selected_record_id(self) -> str | None:
        row = self._models_table.currentRow()
        if 0 <= row < len(self._record_ids):
            return self._record_ids[row]
        return None

    def set_busy(self, busy: bool, message: str = "") -> None:
        self._busy = busy
        self._train_btn.setEnabled(not busy)
        self._eval_btn.setEnabled(not busy)
        self._update_model_buttons()
        if message:
            self._train_output.append(message)

    def reset_session(self) -> None:
        self._busy = False
        self._train_btn.setEnabled(True)
        self._eval_btn.setEnabled(True)
        self._save_btn.setEnabled(False)
        self._train_output.clear()
        self._eval_status.setText("Select a saved model (or train one) and click Test Model in PyBullet.")
        self._record_ids = []
        self._record_owned = []
        self._models_table.setRowCount(0)
        self._update_model_buttons()

    def set_can_save(self, enabled: bool) -> None:
        self._save_btn.setEnabled(enabled)

    def set_training_summary(self, text: str) -> None:
        self._train_output.setPlainText(text)

    def set_eval_status(self, text: str) -> None:
        self._eval_status.setText(text)

    def _on_train(self) -> None:
        self.train_requested.emit({
            "dataset_id": self.current_dataset_id(),
            "model_name": self._model_combo.currentText(),
            "feature_set": self._feature_combo.currentText(),
            "per_pair": self._per_pair.isChecked(),
            "seed": int(self._seed.value()),
            "cv_folds": int(self._cv_folds.value()),
        })

    def _on_reproduce(self) -> None:
        rid = self.selected_record_id()
        if rid:
            self.reproduce_model_requested.emit(rid)

    def _on_delete(self) -> None:
        rid = self.selected_record_id()
        if rid:
            self.delete_model_requested.emit(rid)

    def _on_eval(self) -> None:
        self.evaluate_sim_requested.emit({
            "record_id": self.selected_record_id(),
            "dataset_id": self.current_dataset_id(),
            "gripper": self._eval_gripper.currentText(),
            "object": self._eval_object.currentText(),
            "n_grasps": int(self._eval_n.value()),
        })
