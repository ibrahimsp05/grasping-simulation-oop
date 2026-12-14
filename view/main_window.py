"""Main application window with sidebar navigation and QStackedWidget."""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtGui import QAction, QCloseEvent
from PyQt6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from config import APP_NAME
from view.theme import apply_theme


class MainWindow(QMainWindow):
    """Top-level PyQt6 window hosting pages and emitting navigation signals."""

    navigate_requested = pyqtSignal(str)
    logout_requested = pyqtSignal()
    closing = pyqtSignal()

    NAV_ITEMS: tuple[tuple[str, str, bool], ...] = (
        ("dashboard", "Dashboard", False),
        ("simulate", "Simulate", False),
        ("records", "Grasp Records", False),
        ("train", "Train & Models", False),
        ("results", "Results & Plots", False),
        ("sharing", "Sharing & Merge", False),
        ("reports", "Reports", False),
        ("audit", "Audit Log", False),
        ("users", "Users (Admin)", True),
        ("about", "About", False),
        ("faq", "FAQ", False),
    )

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1220, 780)
        self.setMinimumSize(960, 640)

        self._pages: dict[str, QWidget] = {}
        self._nav_buttons: dict[str, QPushButton] = {}
        self._admin_only_keys: set[str] = {k for k, _, admin in self.NAV_ITEMS if admin}

        central = QWidget(self)
        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # Sidebar
        self._sidebar = QFrame()
        self._sidebar.setObjectName("sidebar")
        self._sidebar.setFixedWidth(210)
        side_layout = QVBoxLayout(self._sidebar)
        side_layout.setContentsMargins(14, 18, 14, 14)
        side_layout.setSpacing(6)

        brand = QLabel(APP_NAME)
        brand.setObjectName("sidebarBrand")
        brand.setWordWrap(True)
        side_layout.addWidget(brand)

        self._user_badge = QLabel("Not signed in")
        self._user_badge.setObjectName("userBadge")
        self._user_badge.setWordWrap(True)
        side_layout.addWidget(self._user_badge)
        side_layout.addSpacing(8)

        for key, label, _ in self.NAV_ITEMS:
            # "&&" shows a literal "&"; a single "&" is read as a shortcut marker.
            btn = QPushButton(label.replace("&", "&&"))
            btn.setObjectName("navButton")
            btn.setCheckable(True)
            btn.setAccessibleName(f"Navigate to {label}")
            btn.setToolTip(f"Open the {label} page")
            btn.clicked.connect(lambda _checked=False, k=key: self.navigate_requested.emit(k))
            self._nav_buttons[key] = btn
            side_layout.addWidget(btn)

        side_layout.addStretch(1)

        self._logout_btn = QPushButton("Log Out")
        self._logout_btn.setObjectName("logoutButton")
        self._logout_btn.setAccessibleName("Log out of current account")
        self._logout_btn.setToolTip("Sign out and return to the main menu")
        self._logout_btn.clicked.connect(self.logout_requested.emit)
        side_layout.addWidget(self._logout_btn)

        # Page stack
        self._stack = QStackedWidget()
        self._stack.setObjectName("pageStack")

        root_layout.addWidget(self._sidebar)
        root_layout.addWidget(self._stack, stretch=1)
        self.setCentralWidget(central)

        self._build_view_menu()
        self.set_authenticated(None, is_admin=False)

    def _build_view_menu(self) -> None:
        view_menu = self.menuBar().addMenu("&View")

        self._high_contrast_action = QAction("High Contrast Mode", self)
        self._high_contrast_action.setCheckable(True)
        self._high_contrast_action.setShortcut("Ctrl+Shift+H")
        self._high_contrast_action.toggled.connect(self._apply_view_theme)
        view_menu.addAction(self._high_contrast_action)

        self._large_text_action = QAction("Large Text Mode", self)
        self._large_text_action.setCheckable(True)
        self._large_text_action.setShortcut("Ctrl+Shift+L")
        self._large_text_action.toggled.connect(self._apply_view_theme)
        view_menu.addAction(self._large_text_action)

    def _apply_view_theme(self) -> None:
        app = QApplication.instance()
        if isinstance(app, QApplication):
            apply_theme(
                app,
                high_contrast=self._high_contrast_action.isChecked(),
                large_text=self._large_text_action.isChecked(),
            )

    # page registry
    def register_page(self, key: str, widget: QWidget) -> None:
        self._pages[key] = widget
        self._stack.addWidget(widget)

    def show_page(self, key: str) -> None:
        widget = self._pages.get(key)
        if widget is None:
            return
        self._stack.setCurrentWidget(widget)
        for nav_key, btn in self._nav_buttons.items():
            btn.setChecked(nav_key == key)

    def set_authenticated(self, username: str | None, is_admin: bool = False) -> None:
        logged_in = username is not None
        self._sidebar.setVisible(logged_in)
        if logged_in:
            role_label = "Administrator" if is_admin else "Standard User"
            self._user_badge.setText(f"{username}\n({role_label})")
            self.statusBar().showMessage(f"Signed in as {username} ({role_label})")
        else:
            self._user_badge.setText("Not signed in")
            self.statusBar().showMessage("Ready")

        for key in self._admin_only_keys:
            if key in self._nav_buttons:
                self._nav_buttons[key].setVisible(is_admin)

    # dialogs
    def show_error(self, message: str, title: str = "Error") -> None:
        QMessageBox.critical(self, title, message)

    def show_info(self, message: str, title: str = "Information") -> None:
        QMessageBox.information(self, title, message)

    def confirm(self, message: str, title: str = "Confirm") -> bool:
        reply = QMessageBox.question(
            self,
            title,
            message,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return reply == QMessageBox.StandardButton.Yes

    def closeEvent(self, event: QCloseEvent) -> None:
        self.closing.emit()
        super().closeEvent(event)
