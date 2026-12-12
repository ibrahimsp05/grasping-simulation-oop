"""Modal dialog shown on first launch to create the initial administrator account."""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class AdminSetupDialog(QDialog):
    """Collects initial admin credentials and emits ``setup_requested``."""

    setup_requested = pyqtSignal(str, str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Initial Administrator Setup")
        self.setModal(True)
        self.setMinimumWidth(400)

        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        title = QLabel("Create Administrator Account")
        title.setObjectName("pageTitle")
        layout.addWidget(title)

        desc = QLabel(
            "No administrator account exists yet. Create the initial admin account "
            "to manage users, simulations, and ML models."
        )
        desc.setWordWrap(True)
        layout.addWidget(desc)

        form = QFormLayout()
        self._username = QLineEdit("admin")
        self._username.setAccessibleName("Administrator username")
        self._username.setToolTip("Choose the initial administrator username (at least 3 characters)")
        self._password = QLineEdit()
        self._password.setEchoMode(QLineEdit.EchoMode.Password)
        self._password.setAccessibleName("Administrator password")
        self._password.setToolTip("Choose a password of at least 6 characters")
        self._confirm = QLineEdit()
        self._confirm.setEchoMode(QLineEdit.EchoMode.Password)
        self._confirm.setAccessibleName("Confirm administrator password")
        self._confirm.setToolTip("Re-enter the password to confirm")

        form.addRow("Username:", self._username)
        form.addRow("Password:", self._password)
        form.addRow("Confirm Password:", self._confirm)
        layout.addLayout(form)

        self._error_label = QLabel()
        self._error_label.setObjectName("errorLabel")
        self._error_label.setWordWrap(True)
        self._error_label.setVisible(False)
        layout.addWidget(self._error_label)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        create_btn = QPushButton("Create Admin")
        create_btn.setObjectName("primaryButton")
        create_btn.setDefault(True)
        create_btn.clicked.connect(self._on_submit)
        buttons.addWidget(cancel_btn)
        buttons.addWidget(create_btn)
        layout.addLayout(buttons)

    def _on_submit(self) -> None:
        self._error_label.setVisible(False)
        if self._password.text() != self._confirm.text():
            self.show_error("Passwords do not match.")
            return
        self.setup_requested.emit(self._username.text().strip(), self._password.text())

    def show_error(self, message: str) -> None:
        self._error_label.setText(message)
        self._error_label.setVisible(True)
