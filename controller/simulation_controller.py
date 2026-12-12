"""Controller wiring PyBullet simulation and grasp record browsing to the UI."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable

import pandas as pd
from PyQt6.QtCore import QObject

from controller.workers import WorkerManager
from model.entities import User
from model.exceptions import AppError
from model.grasp_service import GraspService
from model.ml import evaluation
from model.simulation import SimulationRequest, SimulationService
from model.simulation.exceptions import SimulationCancelled, SimulationError
from view.main_window import MainWindow
from view.pages.grasp_records_page import GraspRecordsPage
from view.pages.simulate_page import SimulatePage
from view.widgets import evaluation_plots as plots


class SimulationController(QObject):
    """Handles background PyBullet data collection and Grasp Records table state."""

    def __init__(
        self,
        window: MainWindow,
        simulate_page: SimulatePage,
        records_page: GraspRecordsPage,
        sim_service: SimulationService,
        grasp_service: GraspService,
        workers: WorkerManager,
        get_user: Callable[[], User | None],
        on_data_updated: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(window)
        self._window = window
        self._sim_page = simulate_page
        self._records_page = records_page
        self._sim_service = sim_service
        self._grasp_service = grasp_service
        self._workers = workers
        self._get_user = get_user
        self._on_data_updated = on_data_updated

        self._stop_event = threading.Event()
        self._session_id: int = 0
        self._current_dataset_path: Path | None = None
        self._loaded_frame: pd.DataFrame = pd.DataFrame()
        self._filtered_frame: pd.DataFrame = pd.DataFrame()
        self._records_dirty: bool = True

        self._sim_page.run_requested.connect(self._start_simulation)
        self._sim_page.stop_requested.connect(self._stop_simulation)

        self._records_page.dataset_changed.connect(self._load_dataset)
        self._records_page.filter_changed.connect(self._apply_filters)
        self._records_page.import_requested.connect(self._import_csv)
        self._records_page.export_requested.connect(self._export_csv)
        self._records_page.delete_own_requested.connect(self._delete_own_grasps)
        self._records_page.refresh_requested.connect(lambda: self.refresh_records(force=True))

    def request_stop(self) -> None:
        self._stop_event.set()

    def reset_session(self) -> None:
        self._session_id += 1
        self._stop_event.set()
        self._current_dataset_path = None
        self._loaded_frame = pd.DataFrame()
        self._filtered_frame = pd.DataFrame()
        self._records_dirty = True
        self._sim_page.reset_session()
        self._records_page.set_table_data(
            self._filtered_frame,
            self._grasp_service.summarize(self._filtered_frame),
        )

    # ------------------------------------------------------------ simulation
    def _start_simulation(self, params: dict) -> None:
        request = SimulationRequest(
            gripper=params["gripper"],
            object=params["object"],
            n_grasps=params["n_grasps"],
            balanced=params["balanced"],
            seed=params["seed"],
            gui=params["gui"],
        )
        try:
            request.validate()
        except SimulationError as exc:
            self._window.show_error(str(exc), "Invalid Simulation Parameters")
            return

        self._stop_event.clear()
        sid = self._session_id
        self._sim_page.set_running(True, f"Running {request.gripper} × {request.object} ({request.n_grasps} grasps)…")

        def _task(progress_cb):
            def _on_sim_progress(prog) -> None:
                if prog.per_class:
                    kept_s = min(prog.successes, prog.per_class)
                    kept_f = min(prog.failures, prog.per_class)
                    done = kept_s + kept_f
                    target = 2 * prog.per_class
                    msg = (
                        f"Attempts: {prog.attempts}/{prog.max_attempts} | "
                        f"Collected: {done}/{target} "
                        f"(success={kept_s}/{prog.per_class}, fail={kept_f}/{prog.per_class})"
                    )
                else:
                    done = prog.attempts
                    target = prog.max_attempts
                    msg = (
                        f"Attempts: {prog.attempts}/{prog.max_attempts} "
                        f"(success={prog.successes}, fail={prog.failures})"
                    )
                progress_cb(int(done), int(target), msg)

            dataset = self._sim_service.run_collection(
                request,
                on_progress=_on_sim_progress,
                should_stop=self._stop_event.is_set,
            )
            return dataset.frame

        self._workers.start(
            _task,
            pass_progress=True,
            on_progress=lambda cur, tot, msg, s=sid: self._on_simulation_progress(s, cur, tot, msg),
            on_finished=lambda frame, s=sid: self._on_simulation_finished(s, frame, request),
            on_error=lambda exc, s=sid: self._on_simulation_error(s, exc),
        )

    def _on_simulation_progress(self, session_id: int, current: int, total: int, message: str) -> None:
        if session_id != self._session_id:
            return
        self._sim_page.set_progress(current, total, message)

    def _stop_simulation(self) -> None:
        self._stop_event.set()
        self._sim_page.set_progress(0, 0, "Stopping after current grasp…")

    def _on_simulation_finished(self, session_id: int, frame: pd.DataFrame, request: SimulationRequest) -> None:
        if session_id != self._session_id:
            return
        self._sim_page.set_running(False)
        user = self._get_user()
        username = user.username if user else "anonymous"
        save_failed = False
        try:
            saved = self._grasp_service.append_simulation_results(frame, username)
        except AppError as exc:
            self._window.show_error(str(exc))
            saved = 0
            save_failed = True

        summary = self._grasp_service.summarize(frame)
        fig = None
        if not frame.empty:
            try:
                fig = plots.grasp_configuration_figure(
                    evaluation.grasp_configurations(frame, title=f"{request.gripper} × {request.object}")
                )
            except Exception:
                fig = None

        save_note = (
            "Failed to save rows to storage/grasps.csv."
            if save_failed
            else f"Appended {saved} rows to storage/grasps.csv."
        )
        status = (
            f"Completed: {summary.total} grasps ({summary.successes} successes, "
            f"{summary.failures} failures, {summary.success_rate:.1%}). "
            f"{save_note}"
        )
        self._sim_page.set_result_summary(status, fig)
        self._records_dirty = True
        if self._on_data_updated:
            self._on_data_updated()

    def _on_simulation_error(self, session_id: int, exc: Exception) -> None:
        if session_id != self._session_id:
            return
        if isinstance(exc, SimulationCancelled):
            self._sim_page.set_running(False, f"Simulation stopped: {exc}.")
            return
        self._sim_page.set_running(False, f"Simulation failed: {exc}")
        self._window.show_error(str(exc), "Simulation Error")

    # ------------------------------------------------------------ records
    def refresh_records(self, force: bool = False) -> None:
        if not force and not self._records_dirty:
            return
        datasets = self._grasp_service.available_datasets()
        if self._current_dataset_path is None and datasets:
            self._current_dataset_path = datasets[0]
        self._records_page.set_datasets(datasets, self._current_dataset_path)
        self._load_dataset(str(self._current_dataset_path) if self._current_dataset_path else "")
        self._records_dirty = False

    def _load_dataset(self, path_str: str) -> None:
        self._current_dataset_path = Path(path_str) if path_str else None
        try:
            self._loaded_frame = self._grasp_service.load_dataset(
                self._current_dataset_path, actor=self._get_user()
            )
        except AppError as exc:
            self._window.show_error(str(exc))
            self._loaded_frame = pd.DataFrame()
        summary = self._grasp_service.summarize(self._loaded_frame)
        self._records_page.set_filter_options(summary.grippers, summary.objects)
        self._filtered_frame = self._loaded_frame
        self._records_page.set_table_data(self._filtered_frame, summary)

    def _apply_filters(self, gripper: str, obj: str, outcome: str) -> None:
        self._filtered_frame = self._grasp_service.filter_grasps(self._loaded_frame, gripper, obj, outcome)
        summary = self._grasp_service.summarize(self._filtered_frame)
        self._records_page.set_table_data(self._filtered_frame, summary)

    def _import_csv(self, path_str: str) -> None:
        user = self._get_user()
        if user is None:
            return
        try:
            frame = self._grasp_service.import_csv(path_str, user.username)
        except AppError as exc:
            self._window.show_error(str(exc), "Import Failed")
            return
        self._window.show_info(f"Imported {len(frame)} rows into storage/grasps.csv.")
        self.refresh_records(force=True)
        if self._on_data_updated:
            self._on_data_updated()

    def _export_csv(self, dest_str: str) -> None:
        user = self._get_user()
        if user is None:
            return
        try:
            dest = self._grasp_service.export_csv(self._filtered_frame, dest_str, user.username)
        except AppError as exc:
            self._window.show_error(str(exc), "Export Failed")
            return
        self._window.show_info(f"Exported {len(self._filtered_frame)} rows to:\n{dest}")

    def _delete_own_grasps(self) -> None:
        user = self._get_user()
        if user is None:
            return
        scope = "all stored grasps" if user.is_admin else "all of your generated grasps"
        if not self._window.confirm(f"Delete {scope} from storage/grasps.csv?", "Delete Grasps"):
            return
        try:
            removed = self._grasp_service.delete_own_grasps(user)
        except AppError as exc:
            self._window.show_error(str(exc), "Delete Failed")
            return
        self._window.show_info(f"Deleted {removed} grasp rows.")
        self.refresh_records(force=True)
        if self._on_data_updated:
            self._on_data_updated()
