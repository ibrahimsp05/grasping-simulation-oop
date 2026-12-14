"""Public landing page shown before authentication."""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from config import APP_NAME


class MainMenuPage(QWidget):
    """Welcome screen with entry points to Login, About, and FAQ."""

    login_clicked = pyqtSignal()
    about_clicked = pyqtSignal()
    faq_clicked = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        outer = QVBoxLayout(self)
        outer.setAlignment(Qt.AlignmentFlag.AlignCenter)

        card = QFrame()
        card.setObjectName("card")
        card.setMaximumWidth(560)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(36, 36, 36, 36)
        layout.setSpacing(16)

        title = QLabel(APP_NAME)
        title.setObjectName("heroTitle")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)

        subtitle = QLabel(
            "PyBullet Robotic Grasping Simulation & Machine Learning Grasp Success Classifier.\n"
            "Sample grasps around objects, train classifiers, and evaluate predictions in real time."
        )
        subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)

        layout.addSpacing(8)

        login_btn = QPushButton("Login")
        login_btn.setObjectName("primaryButton")
        login_btn.setMinimumHeight(42)
        login_btn.clicked.connect(self.login_clicked.emit)
        layout.addWidget(login_btn)

        row = QHBoxLayout()
        about_btn = QPushButton("About Project")
        about_btn.clicked.connect(self.about_clicked.emit)
        faq_btn = QPushButton("FAQ && Help")
        faq_btn.clicked.connect(self.faq_clicked.emit)
        row.addWidget(about_btn)
        row.addWidget(faq_btn)
        layout.addLayout(row)

        outer.addWidget(card)
