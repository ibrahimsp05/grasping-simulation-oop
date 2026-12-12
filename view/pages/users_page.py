"""Admin-only user management page."""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from model.entities import User


class UsersPage(QWidget):
    """Allows administrators to inspect, create, promote/demote, toggle, and delete users."""

    refresh_requested = pyqtSignal()
    create_user_requested = pyqtSignal(str, str, str)
    toggle_role_requested = pyqtSignal(str, str)
    toggle_active_requested = pyqtSignal(str, bool)
    delete_user_requested = pyqtSignal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._users: list[User] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(14)

        top = QHBoxLayout()
        title = QLabel("User Administration")
        title.setObjectName("pageTitle")
        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self.refresh_requested.emit)
        top.addWidget(title)
        top.addStretch(1)
        top.addWidget(refresh_btn)
        layout.addLayout(top)

        self._table = QTableWidget(0, 4)
        self._table.setHorizontalHeaderLabels(["Username", "Role", "Status", "Created"])
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._table.itemSelectionChanged.connect(self._update_action_buttons)
        layout.addWidget(self._table, stretch=1)

        actions = QHBoxLayout()
        self._role_btn = QPushButton("Toggle Admin / User Role")
        self._role_btn.setAccessibleName("Toggle selected user role")
        self._role_btn.setToolTip("Promote a standard user to admin or demote an admin to user")
        self._role_btn.clicked.connect(self._on_toggle_role)
        self._status_btn = QPushButton("Activate / Deactivate")
        self._status_btn.setAccessibleName("Toggle selected user active status")
        self._status_btn.setToolTip("Enable or disable login access for the selected user")
        self._status_btn.clicked.connect(self._on_toggle_active)
        self._del_btn = QPushButton("Delete Selected User")
        self._del_btn.setObjectName("dangerButton")
        self._del_btn.setAccessibleName("Delete selected user account")
        self._del_btn.setToolTip("Permanently remove the selected user account")
        self._del_btn.clicked.connect(self._on_delete)
        actions.addWidget(self._role_btn)
        actions.addWidget(self._status_btn)
        actions.addWidget(self._del_btn)
        actions.addStretch(1)
        layout.addLayout(actions)
        self._update_action_buttons()

        create_card = QFrame()
        create_card.setObjectName("card")
        c_layout = QVBoxLayout(create_card)
        c_title = QLabel("Add New User")
        c_title.setObjectName("sectionTitle")
        c_layout.addWidget(c_title)

        form = QFormLayout()
        self._new_user = QLineEdit()
        self._new_user.setAccessibleName("New username")
        self._new_user.setToolTip("Username for the new account (at least 3 characters)")
        self._new_pass = QLineEdit()
        self._new_pass.setEchoMode(QLineEdit.EchoMode.Password)
        self._new_pass.setAccessibleName("New user password")
        self._new_pass.setToolTip("Initial password (at least 6 characters)")
        self._new_role = QComboBox()
        self._new_role.addItems(["user", "admin"])
        self._new_role.setAccessibleName("New user role")
        self._new_role.setToolTip("Assign standard user or administrator privileges")
        form.addRow("Username:", self._new_user)
        form.addRow("Password:", self._new_pass)
        form.addRow("Role:", self._new_role)
        c_layout.addLayout(form)

        add_btn = QPushButton("Create User")
        add_btn.setObjectName("primaryButton")
        add_btn.setAccessibleName("Create new user account")
        add_btn.setToolTip("Create the new user account with the entered credentials and role")
        add_btn.clicked.connect(self._on_create)
        c_layout.addWidget(add_btn)
        layout.addWidget(create_card)

    def set_users(self, users: list[User]) -> None:
        self._users = list(users)
        self._table.setRowCount(len(users))
        for row_idx, user in enumerate(users):
            self._table.setItem(row_idx, 0, QTableWidgetItem(user.username))
            self._table.setItem(row_idx, 1, QTableWidgetItem(user.role))
            self._table.setItem(row_idx, 2, QTableWidgetItem("Active" if user.active else "Disabled"))
            self._table.setItem(row_idx, 3, QTableWidgetItem(user.created_at))
        self._table.clearSelection()
        self._update_action_buttons()

    def _update_action_buttons(self) -> None:
        has_sel = self._selected_user() is not None
        self._role_btn.setEnabled(has_sel)
        self._status_btn.setEnabled(has_sel)
        self._del_btn.setEnabled(has_sel)

    def clear_create_inputs(self) -> None:
        self._new_user.clear()
        self._new_pass.clear()

    def _selected_user(self) -> User | None:
        row = self._table.currentRow()
        if 0 <= row < len(self._users):
            return self._users[row]
        return None

    def _on_toggle_role(self) -> None:
        user = self._selected_user()
        if user is None:
            return
        new_role = "user" if user.is_admin else "admin"
        self.toggle_role_requested.emit(user.username, new_role)

    def _on_toggle_active(self) -> None:
        user = self._selected_user()
        if user is None:
            return
        self.toggle_active_requested.emit(user.username, not user.active)

    def _on_delete(self) -> None:
        user = self._selected_user()
        if user is None:
            return
        self.delete_user_requested.emit(user.username)

    def _on_create(self) -> None:
        self.create_user_requested.emit(
            self._new_user.text().strip(),
            self._new_pass.text(),
            self._new_role.currentText(),
        )
