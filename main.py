"""Application entry point for the Robotic Grasp Planner PyQt6 GUI."""

from __future__ import annotations

import sys

from PyQt6.QtWidgets import QApplication, QDialog

from config import DEFAULT_DATASET_PATH, MODELS_DIR, STORAGE_DIR
from controller.app_controller import AppController
from model.auth_service import AuthService
from model.exceptions import AppError
from model.grasp_service import GraspService
from model.ml import FileModelStore
from model.persistence import (
    ActivityLogRepository,
    CsvDatabase,
    GraspRepository,
    ReportRepository,
    UserRepository,
)
from model.report_service import ReportService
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
        db = CsvDatabase(STORAGE_DIR)
        user_repo = UserRepository(db)
        grasp_repo = GraspRepository(db)
        log_repo = ActivityLogRepository(db)
        report_repo = ReportRepository(db)

        auth = AuthService(user_repo, log_repo)
        if not ensure_admin_exists(window, auth):
            return 0

        grasps = GraspService(grasp_repo, log_repo, DEFAULT_DATASET_PATH)
        sim_service = SimulationService()
        model_store = FileModelStore(MODELS_DIR)
        reports = ReportService(grasps, log_repo, user_repo, report_repo, model_store)
    except AppError as exc:
        window.show_error(str(exc), "Startup Error")
        return 1

    # Keep a strong reference to the controller for the lifetime of the window
    window._controller = AppController(  # noqa: SLF001
        window=window,
        auth=auth,
        grasps=grasps,
        sim_service=sim_service,
        model_store=model_store,
        reports=reports,
        logs=log_repo,
    )
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
