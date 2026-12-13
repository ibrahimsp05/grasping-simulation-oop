"""FAQ & Help page."""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget


class FaqPage(QWidget):
    """Frequently Asked Questions page accessible before and after login."""

    back_requested = pyqtSignal()

    QA_ITEMS: tuple[tuple[str, str], ...] = (
        (
            "How does grasp data collection work?",
            "The Simulate page samples candidate grasp poses on a sphere around the target object, "
            "executes each grasp in PyBullet (approach, close fingers, lift, hold), and records both "
            "the planned pose and the measured post-close pose along with contact counts.",
        ),
        (
            "Why does the classifier train on planned_x..planned_yaw instead of x..yaw?",
            "During live testing, the classifier must predict whether a grasp will succeed *before* "
            "the fingers close. Training on planned poses ensures train and test features match.",
        ),
        (
            "What does 'Per-pair model' mean?",
            "When enabled, the trainer fits one classifier per (gripper, object) combination "
            "and routes predictions to the matching pair model automatically.",
        ),
        (
            "Who can access my datasets and saved models?",
            "Only you (and administrators), unless you share them. Bundled datasets are readable by everyone. "
            "Open Sharing & Merge, select a dataset or model, pick a user and choose Read-only or Can edit.",
        ),
        (
            "What do 'Read-only' and 'Can edit' allow?",
            "Read-only: view rows, train on the data, load, plot, test and reproduce models, and use a "
            "dataset as a merge source. Can edit: also add or delete grasp rows, rename, edit model notes, "
            "and merge into the dataset. Only the owner can delete, share, or revoke access.",
        ),
        (
            "How does merging datasets work?",
            "Tick two or more datasets you can read on the Sharing & Merge page. The result is a new dataset you "
            "own (or is added to one you can edit). Originals are never changed. Duplicate grasps can be dropped "
            "and classes rebalanced per gripper/object pair; a source_dataset column records where rows came from.",
        ),
        (
            "What does the Audit Log record?",
            "Every sign-in, simulation, import, export, training run, share, revoke, merge and deletion, plus any "
            "attempt that was refused for lack of permission (shown as DENIED). You see your own actions and "
            "everything done to datasets and models you own; administrators see everything.",
        ),
        (
            "Why is balanced accuracy reported during live simulation testing?",
            "Freshly sampled grasps fail more often than they succeed, so balanced accuracy avoids "
            "inflated scores from predicting the majority class.",
        ),
    )

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(14)

        top = QHBoxLayout()
        title = QLabel("Frequently Asked Questions")
        title.setObjectName("pageTitle")
        self._back_btn = QPushButton("← Back")
        self._back_btn.clicked.connect(self.back_requested.emit)
        top.addWidget(title)
        top.addStretch(1)
        top.addWidget(self._back_btn)
        layout.addLayout(top)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        c_layout = QVBoxLayout(container)
        c_layout.setSpacing(10)

        for question, answer in self.QA_ITEMS:
            card = QFrame()
            card.setObjectName("card")
            card_layout = QVBoxLayout(card)
            q_lbl = QLabel(f"<b>{question}</b>")
            q_lbl.setWordWrap(True)
            a_lbl = QLabel(answer)
            a_lbl.setWordWrap(True)
            card_layout.addWidget(q_lbl)
            card_layout.addWidget(a_lbl)
            c_layout.addWidget(card)

        c_layout.addStretch(1)
        scroll.setWidget(container)
        layout.addWidget(scroll, stretch=1)

    def set_back_visible(self, visible: bool) -> None:
        self._back_btn.setVisible(visible)
