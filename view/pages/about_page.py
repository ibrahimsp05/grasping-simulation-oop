"""About page describing the coursework project and architecture."""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from config import APP_NAME, APP_VERSION


class AboutPage(QWidget):
    """Informational page accessible both before and after login."""

    back_requested = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(14)

        top = QHBoxLayout()
        title = QLabel(f"About {APP_NAME} (v{APP_VERSION})")
        title.setObjectName("pageTitle")
        self._back_btn = QPushButton("← Back")
        self._back_btn.clicked.connect(self.back_requested.emit)
        top.addWidget(title)
        top.addStretch(1)
        top.addWidget(self._back_btn)
        layout.addLayout(top)

        card = QFrame()
        card.setObjectName("card")
        c_layout = QVBoxLayout(card)
        c_layout.setContentsMargins(22, 20, 22, 20)
        c_layout.setSpacing(10)

        body = QLabel(
            "<h3>Overview</h3>"
            "<p>This desktop application integrates <b>PyBullet</b> robotic grasp simulation, "
            "<b>scikit-learn</b> grasp-success classification, and a <b>PyQt6</b> interface "
            "built with a strict Model–View–Controller (MVC) architecture.</p>"
            "<h3>Supported Components</h3>"
            "<ul>"
            "<li><b>Grippers:</b> Robotiq 2F-85 (two-finger) and Schunk SDH (three-finger)</li>"
            "<li><b>Objects:</b> Cube and Cylinder</li>"
            "<li><b>Classifiers:</b> Logistic Regression, RBF SVM, Random Forest, k-NN, MLP</li>"
            "<li><b>Persistence:</b> Pandas-backed CSV storage for users, grasp records, reports, and activity logs; "
            "per-user joblib model store</li>"
            "</ul>"
            "<h3>Developers</h3>"
            "<p>COMP0213 — Object Oriented Programming for Robotics and AI (2026/27)</p>"
            "<ul>"
            "<li>Group Member 1 — Timeo Ayme</li>"
            "<li>Group Member 2 — Krishnan Adaikkappan</li>"
            "<li>Group Member 3 — Ibrahim Syawwal Sofian</li>"
            "<li>Group Member 4 — Bowen Cheong</li>"
            "</ul>"
        )
        body.setWordWrap(True)
        c_layout.addWidget(body)
        layout.addWidget(card)
        layout.addStretch(1)

    def set_back_visible(self, visible: bool) -> None:
        self._back_btn.setVisible(visible)
