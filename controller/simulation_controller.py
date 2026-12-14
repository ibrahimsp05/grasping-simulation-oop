"""Controller wiring PyBullet simulation and grasp record browsing to the UI."""

from __future__ import annotations

import threading
from typing import Callable

import pandas as pd
from PyQt6.QtCore import QObject

from controller.formatting import dataset_choices, owner_text
from controller.workers import WorkerManager
from model.dataset_service import DatasetService
from model.entities import Permission, User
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
        dataset_service: DatasetService,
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
        self._datasets = dataset_service
        self._workers = workers
        self._get_user = get_user
        self._on_data_updated = on_data_updated

        self._stop_event = threading.Event()
        self._session_id: int = 0
        self._current_dataset_id: str | None = None
        self._loaded_frame: pd.DataFrame = pd.DataFrame()
        self._filtered_frame: pd.DataFrame = pd.DataFrame()
        self._records_dirty: bool = True

        self._sim_page.run_requested.connect(self._start_simulation)
        self._sim_page.stop_requested.connect(self._stop_simulation)

        self._records_page.dataset_changed.connect(self._load_dataset)
        self._records_page.filter_changed.connect(self._apply_filters)
        self._records_page.import_requested.connect(self._import_csv)
        self._records_page.export_requested.connect(self._export_csv)
        self._records_page.delete_rows_requested.connect(self._delete_rows)
        self._records_page.delete_dataset_requested.connect(self._delete_dataset)
        self._records_page.refresh_requested.connect(lambda: self.refresh_records(force=True))

    def mark_records_dirty(self) -> None:
        """Reload the records page next time it is shown (data changed elsewhere)."""
        self._records_dirty = True

    def request_stop(self) -> None:
        self._stop_event.set()

    def reset_session(self) -> None:
        self._session_id += 1
        self._stop_event.set()
        self._current_dataset_id = None
        self._loaded_frame = pd.DataFrame()
        self._filtered_frame = pd.DataFrame()
        self._records_dirty = True
        self._sim_page.reset_session()
        self._records_page.set_table_data(
            self._filtered_frame,
            self._grasp_service.summarize(self._filtered_frame),
        )

    # simulation
    def refresh_targets(self) -> None:
        """Offer the datasets the user may add simulated grasps to."""
        user = self._get_user()
        if user is None:
            return
        try:
            items = self._datasets.list_accessible(user)
        except AppError as exc:
            self._window.show_error(str(exc))
            return
        self._sim_page.set_target_datasets(dataset_choices(items, user, Permission.EDIT))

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
        self._sim_page.set_running(True, f"Running {request.gripper} × {request.object} ({request.n_grasps} grasps)...")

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
            on_finished=lambda frame, s=sid: self._on_simulation_finished(s, frame, request, params),
            on_error=lambda exc, s=sid: self._on_simulation_error(s, exc),
        )

    def _on_simulation_progress(self, session_id: int, current: int, total: int, message: str) -> None:
        if session_id != self._session_id:
            return
        self._sim_page.set_progress(current, total, message)

    def _stop_simulation(self) -> None:
        self._stop_event.set()
        self._sim_page.set_progress(0, 0, "Stopping after current grasp...")

    def _on_simulation_finished(
        self, session_id: int, frame: pd.DataFrame, request: SimulationRequest, params: dict
    ) -> None:
        if session_id != self._session_id:
            return
        self._sim_page.set_running(False)
        user = self._get_user()
        if user is None:
            return
        try:
            info = self._grasp_service.save_simulation_results(
                frame, user, dataset_id=params.get("dataset_id"), new_name=params.get("dataset_name", "")
            )
            save_note = f"Saved {len(frame)} rows to dataset '{info.name}'." if info else "Nothing to save."
        except AppError as exc:
            self._window.show_error(str(exc), "Save Failed")
            save_note = f"Rows were NOT saved: {exc}"

        summary = self._grasp_service.summarize(frame)
        fig = None
        if not frame.empty:
            try:
                fig = plots.grasp_configuration_figure(
                    evaluation.grasp_configurations(frame, title=f"{request.gripper} × {request.object}")
                )
            except Exception:
                fig = None

        status = (
            f"Completed: {summary.total} grasps ({summary.successes} successes, "
            f"{summary.failures} failures, {summary.success_rate:.1%}). "
            f"{save_note}"
        )
        self._sim_page.set_result_summary(status, fig)
        self._records_dirty = True
        self.refresh_targets()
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

    # records
    def refresh_records(self, force: bool = False) -> None:
        if not force and not self._records_dirty:
            return
        user = self._get_user()
        if user is None:
            return
        try:
            items = dataset_choices(self._datasets.list_accessible(user), user)
        except AppError as exc:
            self._window.show_error(str(exc))
            items = []
        ids = [dataset_id for _, dataset_id in items]
        if self._current_dataset_id not in ids:
            self._current_dataset_id = ids[0] if ids else None
        self._records_page.set_datasets(items, self._current_dataset_id)
        self._load_dataset(self._current_dataset_id or "")
        self._records_dirty = False

    def _load_dataset(self, dataset_id: str) -> None:
        self._current_dataset_id = dataset_id or None
        user = self._get_user()
        self._loaded_frame = pd.DataFrame()
        access_text, can_edit, can_delete = "No dataset selected. Run a simulation or import a CSV.", False, False
        if self._current_dataset_id and user is not None:
            try:
                info, level = self._datasets.get(user, self._current_dataset_id)
                self._loaded_frame = self._datasets.load(user, self._current_dataset_id)
                access_text = f"'{info.name}' - owner: {owner_text(info.owner, user)} - your access: {level.label}"
                can_edit, can_delete = level >= Permission.EDIT, level >= Permission.OWNER
            except AppError as exc:
                self._window.show_error(str(exc))
        self._records_page.set_access(access_text, can_edit, can_delete)
        summary = self._grasp_service.summarize(self._loaded_frame)
        self._records_page.set_filter_options(summary.grippers, summary.objects)
        self._filtered_frame = self._loaded_frame
        self._records_page.set_table_data(self._filtered_frame, summary)

    def _apply_filters(self, gripper: str, obj: str, outcome: str) -> None:
        # Keep the original index so selected rows map back to dataset rows
        self._filtered_frame = self._grasp_service.filter_grasps(
            self._loaded_frame, gripper, obj, outcome, reset_index=False
        )
        summary = self._grasp_service.summarize(self._filtered_frame)
        self._records_page.set_table_data(self._filtered_frame, summary)

    def _after_change(self) -> None:
        self.refresh_records(force=True)
        self.refresh_targets()
        if self._on_data_updated:
            self._on_data_updated()

    def _import_csv(self, path_str: str) -> None:
        user = self._get_user()
        if user is None:
            return
        try:
            info = self._grasp_service.import_csv(path_str, user)
        except AppError as exc:
            self._window.show_error(str(exc), "Import Failed")
            return
        self._current_dataset_id = info.dataset_id
        self._window.show_info(f"Imported {info.row_count} rows into new dataset '{info.name}'.")
        self._after_change()

    def _export_csv(self, dest_str: str) -> None:
        user = self._get_user()
        if user is None:
            return
        try:
            dest = self._grasp_service.export_csv(
                self._filtered_frame, dest_str, user, dataset_id=self._current_dataset_id or ""
            )
        except AppError as exc:
            self._window.show_error(str(exc), "Export Failed")
            return
        self._window.show_info(f"Exported {len(self._filtered_frame)} rows to:\n{dest}")

    def _delete_rows(self, displayed_rows: list) -> None:
        user = self._get_user()
        if user is None or not self._current_dataset_id:
            return
        positions = [int(self._filtered_frame.index[r]) for r in displayed_rows if 0 <= r < len(self._filtered_frame)]
        if not positions:
            self._window.show_info("Select one or more rows in the table first.")
            return
        if not self._window.confirm(f"Delete {len(positions)} selected rows from this dataset?", "Delete Rows"):
            return
        try:
            removed = self._datasets.delete_rows(user, self._current_dataset_id, positions)
        except AppError as exc:
            self._window.show_error(str(exc), "Delete Failed")
            return
        self._window.show_info(f"Deleted {removed} rows.")
        self._after_change()

    def _delete_dataset(self, dataset_id: str) -> None:
        user = self._get_user()
        if user is None:
            return
        if not self._window.confirm(
            "Permanently delete this dataset? Everyone it is shared with will lose access.", "Delete Dataset"
        ):
            return
        try:
            self._datasets.delete_dataset(user, dataset_id)
        except AppError as exc:
            self._window.show_error(str(exc), "Delete Failed")
            return
        self._current_dataset_id = None
        self._after_change()
