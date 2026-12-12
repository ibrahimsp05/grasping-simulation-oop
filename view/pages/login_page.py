"""Login page."""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class LoginPage(QWidget):
    """Provides username/password login with validation feedback."""

    login_requested = pyqtSignal(str, str)
    back_requested = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        outer = QVBoxLayout(self)
        outer.setAlignment(Qt.AlignmentFlag.AlignCenter)

        card = QFrame()
        card.setObjectName("card")
        card.setMinimumWidth(400)
        card.setMaximumWidth(460)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(28, 28, 28, 28)
        layout.setSpacing(12)

        header = QLabel("Login")
        header.setObjectName("pageTitle")
        header.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(header)

        form = QFormLayout()
        self._login_user = QLineEdit()
        self._login_user.setPlaceholderText("Enter username")
        self._login_user.setAccessibleName("Username")
        self._login_user.setToolTip("Enter your account username")
        self._login_pass = QLineEdit()
        self._login_pass.setEchoMode(QLineEdit.EchoMode.Password)
        self._login_pass.setPlaceholderText("Enter password")
        self._login_pass.setAccessibleName("Password")
        self._login_pass.setToolTip("Enter your account password and press Enter to log in")
        self._login_user.returnPressed.connect(self._login_pass.setFocus)
        self._login_pass.returnPressed.connect(self._submit_login)
        form.addRow("Username:", self._login_user)
        form.addRow("Password:", self._login_pass)
        layout.addLayout(form)

        login_btn = QPushButton("Login")
        login_btn.setObjectName("primaryButton")
        login_btn.setAccessibleName("Submit login credentials")
        login_btn.setToolTip("Sign in with the entered username and password")
        login_btn.clicked.connect(self._submit_login)
        layout.addWidget(login_btn)

        self._status_label = QLabel()
        self._status_label.setObjectName("errorLabel")
        self._status_label.setWordWrap(True)
        self._status_label.setVisible(False)
        layout.addWidget(self._status_label)

        footer = QHBoxLayout()
        back_btn = QPushButton("← Back to Main Menu")
        back_btn.clicked.connect(self.back_requested.emit)
        footer.addWidget(back_btn)
        footer.addStretch(1)
        layout.addLayout(footer)

        outer.addWidget(card)

    def _submit_login(self) -> None:
        self.clear_status()
        self.login_requested.emit(self._login_user.text().strip(), self._login_pass.text())

    def show_error(self, message: str) -> None:
        self._status_label.setText(message)
        self._status_label.setVisible(True)

    def clear_status(self) -> None:
        self._status_label.setVisible(False)
        self._status_label.setText("")

    def clear_inputs(self) -> None:
        self._login_user.clear()
        self._login_pass.clear()
        self.clear_status()
