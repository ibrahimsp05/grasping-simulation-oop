"""Application entry point for the Robotic Grasp Planner PyQt6 GUI."""

from __future__ import annotations

import sys

from PyQt6.QtWidgets import QApplication, QDialog

from config import DATA_DIR, MODELS_DIR, STORAGE_DIR
from controller.app_controller import AppController
from model.app_services import build_services
from model.auth_service import AuthService
from model.exceptions import AppError
from model.simulation import SimulationService
from view.main_window import MainWindow
from view.pages.admin_setup_dialog import AdminSetupDialog
from view.theme import apply_theme


def ensure_admin_exists(window: MainWindow, auth: AuthService) -> bool:
    """Prompt for initial administrator creation on first launch."""
    if not auth.needs_admin_setup():
        return True

    dialog = AdminSetupDialog(window)

    def _on_setup(username: str, password: str) -> None:
        try:
            auth.setup_admin(username, password)
        except AppError as exc:
            dialog.show_error(str(exc))
            return
        dialog.accept()

    dialog.setup_requested.connect(_on_setup)
    accepted = dialog.exec() == QDialog.DialogCode.Accepted
    dialog.deleteLater()
    return accepted


def main() -> int:
    app = QApplication(sys.argv)
    apply_theme(app)

    window = MainWindow()
    try:
        services = build_services(STORAGE_DIR, MODELS_DIR)
        if not ensure_admin_exists(window, services.auth):
            return 0
        # Moves legacy grasps.csv rows into per-user datasets and registers data/*.csv;
        # a no-op once everything is registered.
        services.datasets.migrate_legacy(services.legacy_grasps, DATA_DIR)
        sim_service = SimulationService()
    except AppError as exc:
        window.show_error(str(exc), "Startup Error")
        return 1

    # Keep a strong reference to the controller for the lifetime of the window
    window._controller = AppController(
        window=window,
        auth=services.auth,
        grasps=services.grasps,
        datasets=services.datasets,
        models=services.models,
        sharing=services.sharing,
        audit=services.audit,
        sim_service=sim_service,
        reports=services.reports,
        logs=services.logs,
    )
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
