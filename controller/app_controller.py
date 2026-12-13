"""Top-level application controller managing navigation, session state, and sub-controllers."""

from __future__ import annotations

from PyQt6.QtCore import QObject

from controller.audit_controller import AuditController
from controller.report_controller import ReportController
from controller.sharing_controller import SharingController
from controller.simulation_controller import SimulationController
from controller.training_controller import TrainingController
from controller.workers import WorkerManager
from model.audit_service import AuditService
from model.auth_service import AuthService
from model.dataset_service import DatasetService
from model.entities import User
from model.exceptions import AppError
from model.grasp_service import GraspService
from model.ml import FEATURE_SETS, MODEL_REGISTRY
from model.model_service import ModelService
from model.persistence.database import ActivityLogRepository
from model.report_service import ReportService
from model.sharing_service import SharingService
from model.simulation import SimulationService
from view.main_window import MainWindow
from view.pages.about_page import AboutPage
from view.pages.audit_log_page import AuditLogPage
from view.pages.dashboard_page import DashboardPage
from view.pages.faq_page import FaqPage
from view.pages.grasp_records_page import GraspRecordsPage
from view.pages.login_page import LoginPage
from view.pages.main_menu_page import MainMenuPage
from view.pages.reports_page import ReportsPage
from view.pages.results_page import ResultsPage
from view.pages.sharing_page import SharingPage
from view.pages.simulate_page import SimulatePage
from view.pages.train_page import TrainPage
from view.pages.users_page import UsersPage


class AppController(QObject):
    """Owns the active user session, registers all pages, and coordinates sub-controllers."""

    PUBLIC_PAGES = {"main_menu", "login", "about", "faq"}

    def __init__(
        self,
        window: MainWindow,
        auth: AuthService,
        grasps: GraspService,
        datasets: DatasetService,
        models: ModelService,
        sharing: SharingService,
        audit: AuditService,
        sim_service: SimulationService,
        reports: ReportService,
        logs: ActivityLogRepository,
    ) -> None:
        super().__init__(window)
        self._window = window
        self._auth = auth
        self._grasps = grasps
        self._datasets = datasets
        self._models = models
        self._sim_service = sim_service
        self._reports = reports
        self._logs = logs

        self._current_user: User | None = None
        self._workers = WorkerManager(self)

        # Build pages
        self._main_menu = MainMenuPage()
        self._login_page = LoginPage()
        self._dashboard = DashboardPage()
        self._simulate_page = SimulatePage(
            SimulationService.available_grippers(),
            SimulationService.available_objects(),
        )
        self._records_page = GraspRecordsPage()
        self._train_page = TrainPage(
            sorted(MODEL_REGISTRY),
            list(FEATURE_SETS),
            SimulationService.available_grippers(),
            SimulationService.available_objects(),
        )
        self._results_page = ResultsPage(sorted(MODEL_REGISTRY))
        self._sharing_page = SharingPage()
        self._reports_page = ReportsPage()
        self._audit_page = AuditLogPage()
        self._users_page = UsersPage()
        self._about_page = AboutPage()
        self._faq_page = FaqPage()

        for key, widget in (
            ("main_menu", self._main_menu),
            ("login", self._login_page),
            ("dashboard", self._dashboard),
            ("simulate", self._simulate_page),
            ("records", self._records_page),
            ("train", self._train_page),
            ("results", self._results_page),
            ("sharing", self._sharing_page),
            ("reports", self._reports_page),
            ("audit", self._audit_page),
            ("users", self._users_page),
            ("about", self._about_page),
            ("faq", self._faq_page),
        ):
            self._window.register_page(key, widget)

        # Sub-controllers
        self._sim_controller = SimulationController(
            window=self._window,
            simulate_page=self._simulate_page,
            records_page=self._records_page,
            sim_service=self._sim_service,
            grasp_service=self._grasps,
            dataset_service=self._datasets,
            workers=self._workers,
            get_user=self.current_user,
            on_data_updated=self._on_data_updated,
        )
        self._train_controller = TrainingController(
            window=self._window,
            train_page=self._train_page,
            results_page=self._results_page,
            dataset_service=self._datasets,
            sim_service=self._sim_service,
            model_service=self._models,
            logs=self._logs,
            workers=self._workers,
            get_user=self.current_user,
            on_models_updated=self._refresh_dashboard,
        )
        self._report_controller = ReportController(
            window=self._window,
            reports_page=self._reports_page,
            report_service=self._reports,
            get_user=self.current_user,
        )
        self._sharing_controller = SharingController(
            window=self._window,
            page=self._sharing_page,
            auth=self._auth,
            sharing=sharing,
            datasets=self._datasets,
            models=self._models,
            get_user=self.current_user,
            on_data_updated=self._on_data_updated,
        )
        self._audit_controller = AuditController(
            window=self._window,
            page=self._audit_page,
            audit=audit,
            get_user=self.current_user,
        )

        self._connect_signals()
        self.navigate("main_menu")

    def current_user(self) -> User | None:
        return self._current_user

    # signal wiring
    def _connect_signals(self) -> None:
        self._window.navigate_requested.connect(self.navigate)
        self._window.logout_requested.connect(self._logout)
        self._window.closing.connect(self._on_closing)

        self._main_menu.login_clicked.connect(lambda: self.navigate("login"))
        self._main_menu.about_clicked.connect(lambda: self.navigate("about"))
        self._main_menu.faq_clicked.connect(lambda: self.navigate("faq"))

        self._login_page.login_requested.connect(self._login)
        self._login_page.back_requested.connect(lambda: self.navigate("main_menu"))

        self._about_page.back_requested.connect(self._back_from_info)
        self._faq_page.back_requested.connect(self._back_from_info)

        self._dashboard.navigate_requested.connect(self.navigate)
        self._dashboard.refresh_requested.connect(self._refresh_dashboard)
        self._reports_page.open_audit_requested.connect(lambda: self.navigate("audit"))

        self._users_page.refresh_requested.connect(self._refresh_users)
        self._users_page.create_user_requested.connect(self._admin_create_user)
        self._users_page.toggle_role_requested.connect(self._admin_toggle_role)
        self._users_page.toggle_active_requested.connect(self._admin_toggle_active)
        self._users_page.delete_user_requested.connect(self._admin_delete_user)

    # navigation
    def navigate(self, key: str) -> None:
        if key not in self.PUBLIC_PAGES and self._current_user is None:
            self._window.show_page("login")
            return
        if key == "users" and (self._current_user is None or not self._current_user.is_admin):
            self._window.show_error("Administrator privileges are required.", "Access Denied")
            return

        is_public = self._current_user is None
        self._about_page.set_back_visible(is_public)
        self._faq_page.set_back_visible(is_public)

        if key == "dashboard":
            self._refresh_dashboard()
        elif key == "simulate":
            self._sim_controller.refresh_targets()
        elif key == "records":
            self._sim_controller.refresh_records()
        elif key == "train":
            self._train_controller.refresh()
        elif key == "results":
            self._train_controller.refresh()
            self._train_controller.refresh_plots()
        elif key == "sharing":
            self._sharing_controller.refresh()
        elif key == "reports":
            self._report_controller.refresh()
        elif key == "audit":
            self._audit_controller.refresh()
        elif key == "users":
            self._refresh_users()

        self._window.show_page(key)

    def _back_from_info(self) -> None:
        self.navigate("dashboard" if self._current_user else "main_menu")

    # auth
    def _login(self, username: str, password: str) -> None:
        try:
            user = self._auth.login(username, password)
        except AppError as exc:
            self._login_page.show_error(str(exc))
            return
        self._current_user = user
        self._login_page.clear_inputs()
        self._window.set_authenticated(user.username, is_admin=user.is_admin)
        self.navigate("dashboard")

    def _on_closing(self) -> None:
        self._sim_controller.request_stop()
        self._workers.shutdown()

    def _logout(self) -> None:
        self._auth.logout(self._current_user)
        self._current_user = None
        self._sim_controller.reset_session()
        self._train_controller.reset_session()
        self._window.set_authenticated(None, is_admin=False)
        self.navigate("main_menu")

    # dashboard & users
    def _on_data_updated(self) -> None:
        self._sim_controller.mark_records_dirty()
        self._refresh_dashboard()
        self._train_controller.refresh()

    def _refresh_dashboard(self) -> None:
        if self._current_user is None:
            return
        try:
            frame = self._datasets.combined_rows(self._current_user)
            summary = self._grasps.summarize(frame)
            model_count = len(self._models.list_accessible(self._current_user))
            logs = self._reports.recent_activity(self._current_user, limit=1)
            last_act = (
                f"[{logs.iloc[0]['timestamp']}] {logs.iloc[0]['action']} - {logs.iloc[0]['details']}"
                if not logs.empty
                else "No activity yet."
            )
            self._dashboard.set_dashboard_data(self._current_user.username, summary, model_count, last_act)
        except AppError as exc:
            self._window.show_error(str(exc))

    def _refresh_users(self) -> None:
        if self._current_user is None or not self._current_user.is_admin:
            return
        try:
            users = self._auth.list_users(self._current_user)
        except AppError as exc:
            self._window.show_error(str(exc))
            return
        self._users_page.set_users(users)

    def _admin_create_user(self, username: str, password: str, role: str) -> None:
        if self._current_user is None:
            return
        try:
            self._auth.register_user(username, password, role=role, actor=self._current_user)
        except AppError as exc:
            self._window.show_error(str(exc), "Create User Failed")
            return
        self._users_page.clear_create_inputs()
        self._refresh_users()

    def _admin_toggle_role(self, username: str, new_role: str) -> None:
        if self._current_user is None:
            return
        try:
            self._auth.set_user_role(self._current_user, username, new_role)
        except AppError as exc:
            self._window.show_error(str(exc), "Role Update Failed")
            return
        self._refresh_users()

    def _admin_toggle_active(self, username: str, active: bool) -> None:
        if self._current_user is None:
            return
        try:
            self._auth.set_user_active(self._current_user, username, active)
        except AppError as exc:
            self._window.show_error(str(exc), "Status Update Failed")
            return
        self._refresh_users()

    def _admin_delete_user(self, username: str) -> None:
        if self._current_user is None:
            return
        if not self._window.confirm(f"Permanently delete user '{username}'?", "Delete User"):
            return
        try:
            self._auth.delete_user(self._current_user, username)
        except AppError as exc:
            self._window.show_error(str(exc), "Delete User Failed")
            return
        self._refresh_users()
