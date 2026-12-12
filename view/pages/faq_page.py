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
            "Who can access my saved models?",
            "Saved models are scoped to your username via FileModelStore. Other users cannot load "
            "or delete your saved models.",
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
