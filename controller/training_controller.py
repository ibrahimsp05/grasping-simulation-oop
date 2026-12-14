"""Controller for ML training, saved (own and shared) models, live testing, and all evaluation/bonus views."""

from __future__ import annotations

from typing import Any, Callable

import pandas as pd
from PyQt6.QtCore import QObject

from controller.formatting import dataset_choices, owner_text
from controller.workers import WorkerManager
from model.dataset_service import DatasetService
from model.entities import Permission, User
from model.exceptions import AppError
from model.ml import (
    FEATURE_SETS,
    GraspClassifier,
    GraspDataset,
    TrainingRun,
    compare_records,
    create_model,
    evaluation,
    experiments,
    reproduce,
    run_training,
)
from model.ml.evaluation import classification_metrics
from model.model_service import ModelService
from model.persistence.database import ActivityLogRepository
from model.scoring_service import compare_scorers
from model.simulation import PLANNED_POSE_FEATURES_6D, PLANNED_POSE_FEATURES_7D, SimulationService

ALL_PLANNED_POSE_FEATURES = list(dict.fromkeys([*PLANNED_POSE_FEATURES_6D, *PLANNED_POSE_FEATURES_7D]))
from view.main_window import MainWindow
from view.pages.results_page import ResultsPage
from view.pages.train_page import TrainPage
from view.widgets import evaluation_plots as plots


class TrainingController(QObject):
    """Coordinates training, saving, reproduction, simulator testing, and all evaluation tabs."""

    def __init__(
        self,
        window: MainWindow,
        train_page: TrainPage,
        results_page: ResultsPage,
        dataset_service: DatasetService,
        sim_service: SimulationService,
        model_service: ModelService,
        logs: ActivityLogRepository,
        workers: WorkerManager,
        get_user: Callable[[], User | None],
        on_models_updated: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(window)
        self._window = window
        self._train_page = train_page
        self._results_page = results_page
        self._datasets = dataset_service
        self._sim_service = sim_service
        self._models = model_service
        self._logs = logs
        self._workers = workers
        self._get_user = get_user
        self._on_models_updated = on_models_updated

        self._last_model: Any = None
        self._last_result: Any = None
        self._last_frame: pd.DataFrame | None = None
        self._last_run: TrainingRun | None = None
        self._active_record_id: str | None = None
        self._plots_dirty: bool = True
        self._plots_request_id: int = 0
        self._session_id: int = 0
        self._learning_cache: dict[tuple[Any, ...], Any] = {}
        self._learning_running: bool = False
        self._learning_pending: bool = False
        self._last_eval_data: Any = None

        self._train_page.train_requested.connect(self._start_training)
        self._train_page.save_model_requested.connect(self._save_last_model)
        self._train_page.delete_model_requested.connect(self._delete_model)
        self._train_page.reproduce_model_requested.connect(self._reproduce_model)
        self._train_page.evaluate_sim_requested.connect(self._evaluate_in_simulator)
        self._train_page.refresh_requested.connect(self.refresh)

        self._results_page.refresh_plots_requested.connect(lambda: self.refresh_plots(force=True))
        self._results_page.model_selected.connect(self._on_results_model_selected)
        self._results_page.learning_tab_opened.connect(self._ensure_learning_curve)
        self._results_page.generalisation_requested.connect(self._run_generalisation)
        self._results_page.physics_compare_requested.connect(self._run_physics_comparison)

    def reset_session(self) -> None:
        self._last_model = None
        self._last_result = None
        self._last_frame = None
        self._last_run = None
        self._active_record_id = None
        self._plots_dirty = True
        self._plots_request_id += 1
        self._session_id += 1
        self._learning_cache.clear()
        self._learning_pending = False
        self._last_eval_data = None
        self._train_page.reset_session()
        self._results_page.reset_session()

    def _load_frame(self, dataset_id: str | None, user: User | None, audit: bool = True) -> pd.DataFrame:
        """Rows of a dataset the user can read (empty frame when no dataset is chosen)."""
        if not dataset_id or user is None:
            return pd.DataFrame()
        return self._datasets.load(user, dataset_id, audit=audit)

    def _model_table(self, items: list[tuple[Any, Permission]], user: User) -> pd.DataFrame:
        records = [record for record, _ in items]
        table = compare_records(records) if records else pd.DataFrame(
            columns=["id", "model", "features", "per_pair", "seed", "cv", "cv_accuracy", "test_accuracy", "dataset"]
        )
        if records:
            table.insert(1, "name", [r.label for r in records])
            table["owner"] = [owner_text(r.owner, user) for r in records]
            table["access"] = [level.label for _, level in items]
            table["owned"] = [level == Permission.OWNER for _, level in items]
        else:
            table = table.assign(name=[], owner=[], access=[], owned=[])
        return table

    def refresh(self) -> None:
        user = self._get_user()
        if user is None:
            return
        try:
            self._train_page.set_datasets(dataset_choices(self._datasets.list_accessible(user), user))
            items = self._models.list_accessible(user)
        except AppError as exc:
            self._window.show_error(str(exc))
            return
        records = [record for record, _ in items]
        table = self._model_table(items, user)
        self._train_page.set_saved_models(table)
        self._results_page.set_comparison_table(table.drop(columns=["owned"], errors="ignore"))

        # Auto-load the newest saved model after app restart if nothing is active yet
        if self._last_model is None and records:
            self._load_saved_record(records[0].record_id, user)

        combo_items: list[tuple[str, str]] = []
        if self._last_model is not None and self._active_record_id is None and self._last_run is not None:
            combo_items.append((f"Unsaved: {self._last_run.model_name}", "__unsaved__"))
        for rec in records:
            acc = f"{rec.test_accuracy:.1%}" if rec.test_accuracy is not None else "-"
            combo_items.append((f"{rec.label} ({rec.model_name}, {acc}, {owner_text(rec.owner, user)})",
                                rec.record_id))
        selected = self._active_record_id or ("__unsaved__" if combo_items else None)
        self._results_page.set_available_models(combo_items, selected)

    def _load_saved_record(self, record_id: str, user: User) -> bool:
        try:
            record, _ = self._models.get(user, record_id)
            model = self._models.load(user, record_id)
        except Exception:
            return False
        run_dict = (record.details or {}).get("run")
        if run_dict:
            run = TrainingRun(**run_dict)
        else:
            fs_key = str(record.feature_set).removesuffix(" (planned pose)")
            run = TrainingRun(
                model_name=record.model_name.replace("per_pair:", ""),
                feature_set=fs_key if fs_key in FEATURE_SETS else "pose_6d",
                per_pair=record.model_name.startswith("per_pair:"),
            )
        self._last_model = model
        self._last_run = run
        self._active_record_id = record_id
        self._last_frame = self._resolve_dataset_for_record(record, run, user)
        self._plots_dirty = True
        return True

    def _resolve_dataset_for_record(self, record: Any, run: TrainingRun, user: User) -> pd.DataFrame | None:
        target_fp = getattr(record, "dataset_fingerprint", "") or ""
        feature_set = FEATURE_SETS.get(run.feature_set)
        if target_fp and feature_set is not None:
            for info, _ in self._datasets.list_accessible(user):
                try:
                    candidate = self._load_frame(info.dataset_id, user, audit=False)
                    if candidate.empty:
                        continue
                    fp = GraspDataset(candidate, feature_set, run.pose).balanced(seed=run.seed).fingerprint()
                    if fp == target_fp:
                        return candidate
                except Exception:
                    continue

        try:
            frame = self._load_frame(self._train_page.current_dataset_id(), user, audit=False)
            return frame if not frame.empty else None
        except AppError:
            return None

    def _on_results_model_selected(self, record_id: str) -> None:
        if record_id == "__unsaved__":
            return
        user = self._get_user()
        if user is None:
            return
        if self._load_saved_record(record_id, user):
            self.refresh_plots(force=True)

    # training
    def _start_training(self, params: dict) -> None:
        dataset_id = params.get("dataset_id")
        if not dataset_id:
            self._window.show_error("No training dataset is available.", "Dataset Error")
            return
        try:
            frame = self._load_frame(dataset_id, self._get_user())
        except AppError as exc:
            self._window.show_error(str(exc), "Dataset Error")
            return
        if frame.empty:
            self._window.show_error("The selected dataset is empty.", "Dataset Error")
            return

        run = TrainingRun(
            model_name=params["model_name"],
            feature_set=params["feature_set"],
            per_pair=bool(params["per_pair"]),
            seed=int(params["seed"]),
            cv_folds=int(params["cv_folds"]),
        )
        sid = self._session_id
        self._train_page.set_busy(True, f"Training {run.model_name} ({run.feature_set}, per_pair={run.per_pair})...")
        self._train_page.set_can_save(False)

        self._workers.start(
            lambda: run_training(frame, run),
            on_finished=lambda res, s=sid: self._on_training_finished(s, res, frame, run),
            on_error=lambda exc, s=sid: self._on_training_error(s, exc),
        )

    def _on_training_finished(
        self, session_id: int, payload: tuple[Any, Any], frame: pd.DataFrame, run: TrainingRun
    ) -> None:
        if session_id != self._session_id:
            return
        model, result = payload
        self._last_model = model
        self._last_result = result
        self._last_frame = frame
        self._last_run = run
        self._active_record_id = None

        self._train_page.set_busy(False)
        self._train_page.set_can_save(True)

        lines = [
            f"Model:          {run.model_name}",
            f"Feature set:    {run.feature_set}",
            f"Per-pair mode:  {run.per_pair}",
            f"CV accuracy:    {result.cv_accuracy_mean:.2%}",
            f"Test accuracy:  {result.test_accuracy:.2%}",
        ]
        if hasattr(result, "dataset_fingerprint"):
            lines.append(f"Dataset hash:   {result.dataset_fingerprint}")
        self._train_page.set_training_summary("\n".join(lines))

        user = self._get_user()
        if user:
            self._logs.log(
                user.username,
                "train_model",
                f"Trained {run.model_name} ({run.feature_set}, test_acc={result.test_accuracy:.1%}).",
            )
        self._plots_dirty = True

    def _on_training_error(self, session_id: int, exc: Exception) -> None:
        if session_id != self._session_id:
            return
        self._train_page.set_busy(False)
        self._window.show_error(str(exc), "Training Error")

    # model store & Bonus 3 (Reproduce)
    def _save_last_model(self) -> None:
        user = self._get_user()
        if user is None or self._last_model is None or self._last_result is None:
            return
        try:
            record = self._models.save(user, self._last_model, self._last_result)
        except Exception as exc:
            self._window.show_error(str(exc), "Save Model Error")
            return
        self._active_record_id = record.record_id
        self._train_page.set_can_save(False)
        self._window.show_info(f"Saved model as '{record.record_id}'.")
        self.refresh()
        if self._on_models_updated:
            self._on_models_updated()

    def _delete_model(self, record_id: str) -> None:
        user = self._get_user()
        if user is None:
            return
        if not self._window.confirm(f"Delete saved model '{record_id}'?", "Delete Model"):
            return
        try:
            self._models.delete(user, record_id)
        except AppError as exc:
            self._window.show_error(str(exc), "Delete Error")
            return
        if self._active_record_id == record_id:
            self._last_model = None
            self._last_result = None
            self._last_run = None
            self._active_record_id = None
            self._plots_dirty = True
            self._plots_request_id += 1
            self._train_page.set_can_save(False)
            self._results_page.clear_model_plots()
        self.refresh()
        if self._on_models_updated:
            self._on_models_updated()

    def _reproduce_model(self, record_id: str) -> None:
        user = self._get_user()
        if user is None:
            return
        dataset_id = self._train_page.current_dataset_id()
        if not dataset_id:
            self._window.show_error("No training dataset is available.", "Dataset Error")
            return
        try:
            record, _ = self._models.get(user, record_id)
            frame = self._load_frame(dataset_id, user)
        except AppError as exc:
            self._window.show_error(str(exc))
            return

        sid = self._session_id
        self._train_page.set_busy(True, f"Reproducing '{record_id}'...")
        self._workers.start(
            lambda: reproduce(record, frame),
            on_finished=lambda rep, s=sid: self._on_reproduce_finished(s, record_id, rep),
            on_error=lambda exc, s=sid: self._on_training_error(s, exc),
        )

    def _on_reproduce_finished(self, session_id: int, record_id: str, rep: Any) -> None:
        if session_id != self._session_id:
            return
        self._train_page.set_busy(False)
        msg = (
            f"Reproduction of '{record_id}':\n"
            f"  Same dataset fingerprint: {rep.same_data}\n"
            f"  Exact same scores:        {rep.same_scores}\n"
            f"  CV accuracy:              {rep.result.cv_accuracy_mean:.2%}\n"
            f"  Test accuracy:            {rep.result.test_accuracy:.2%}"
        )
        self._train_page.set_training_summary(msg)
        self._window.show_info(msg, "Reproduce Result")

    # live simulator evaluation
    def _evaluate_in_simulator(self, params: dict) -> None:
        user = self._get_user()
        if user is None:
            return
        record_id = params.get("record_id")
        feature_set_key: str | None = None
        if record_id:
            try:
                record, _ = self._models.get(user, record_id)
                run_dict = (record.details or {}).get("run") or {}
                feature_set_key = run_dict.get("feature_set") or str(record.feature_set).removesuffix(
                    " (planned pose)"
                )
                model = self._models.load(user, record_id)
            except Exception as exc:
                self._window.show_error(str(exc), "Load Model Error")
                return
            label = f"saved model '{record_id}'"
        elif self._last_model is not None:
            model = self._last_model
            feature_set_key = self._last_run.feature_set if self._last_run is not None else None
            label = "latest trained model"
        else:
            self._window.show_error("Train a model or select a saved model first.")
            return

        fs_obj = FEATURE_SETS.get(feature_set_key or "")
        if (fs_obj is not None and fs_obj.needs_execution) or (
            feature_set_key is not None and "contacts" in feature_set_key
        ):
            self._window.show_error(
                "Models trained with finger contact features require post-close contacts and "
                "cannot predict grasp success before execution in live simulator testing.\n\n"
                "Please select or train a planned-pose model (pose_6d, pose_quat, or pose_6d+pair).",
                "Unsupported Model for Live Testing",
            )
            return

        try:
            frame = self._load_frame(params.get("dataset_id"), user)
        except AppError as exc:
            self._window.show_error(str(exc))
            return
        training_seeds = set(frame["seed"].dropna().astype(int)) if "seed" in frame.columns else set()
        gripper, obj, n_grasps = params["gripper"], params["object"], int(params["n_grasps"])

        sid = self._session_id
        self._train_page.set_busy(True)
        self._train_page.set_eval_status(f"Evaluating {label} on {n_grasps} unseen {gripper} × {obj} grasps...")

        def _task():
            out = self._sim_service.evaluate_predictor(
                lambda X, g=gripper, o=obj: model.predict(X.assign(gripper=g, object=o)),
                gripper,
                obj,
                n=n_grasps,
                features=ALL_PLANNED_POSE_FEATURES,
                training_seeds=training_seeds,
            )
            metrics = classification_metrics(out["actual"], out["predicted"])
            return out, metrics

        self._workers.start(
            _task,
            on_finished=lambda res, s=sid: self._on_eval_finished(s, res, label, gripper, obj),
            on_error=lambda exc, s=sid: self._on_eval_error(s, exc),
        )

    def _on_eval_finished(
        self, session_id: int, payload: tuple[pd.DataFrame, Any], label: str, gripper: str, obj: str
    ) -> None:
        if session_id != self._session_id:
            return
        out, metrics = payload
        self._train_page.set_busy(False)
        summary = f"Live test ({label}, {gripper} × {obj}): {metrics.summary()}"
        self._train_page.set_eval_status(summary)
        user = self._get_user()
        if user:
            self._logs.log(user.username, "evaluate_simulator", summary)

    def _on_eval_error(self, session_id: int, exc: Exception) -> None:
        if session_id != self._session_id:
            return
        self._train_page.set_busy(False)
        self._train_page.set_eval_status(f"Evaluation failed: {exc}")
        self._window.show_error(str(exc), "Simulator Evaluation Error")

    # Bonus 1: Evaluation plots & generalisation
    def refresh_plots(self, force: bool = False) -> None:
        if not force and not self._plots_dirty:
            return
        self._plots_dirty = False
        self._plots_request_id += 1
        request_id = self._plots_request_id

        try:
            frame = self._last_frame if self._last_frame is not None else self._load_frame(
                self._train_page.current_dataset_id(), self._get_user(), audit=False
            )
        except AppError as exc:
            self._results_page.clear_grasp_plot(f"Unable to load dataset: {exc}")
            self._results_page.clear_model_plots(f"Unable to load dataset: {exc}")
            return

        if frame is None or frame.empty:
            self._results_page.clear_grasp_plot("No grasp dataset loaded.")
            self._results_page.clear_model_plots()
            return

        try:
            grasp_data = evaluation.grasp_configurations(frame)
            self._results_page.set_grasp_figure(plots.grasp_configuration_figure(grasp_data))
        except Exception as exc:
            self._results_page.clear_grasp_plot(f"Unable to render 3D grasp plot: {exc}")

        model = self._last_model
        run = self._last_run
        if model is None or run is None:
            self._results_page.clear_model_plots()
            return

        # 1. Compute and render fast test-split plots immediately (predict / predict_proba)
        try:
            data = GraspDataset(frame, FEATURE_SETS[run.feature_set], run.pose).balanced(seed=run.seed)
            split = data.split(test_size=run.test_size, seed=run.seed)
            X_test, y_test = split.X_test, split.y_test

            conf_d = evaluation.confusion(model, X_test, y_test)
            roc_d = evaluation.roc(model, X_test, y_test)
            pr_d = evaluation.precision_recall(model, X_test, y_test)
            cal_d = evaluation.calibration(model, X_test, y_test)
        except Exception as exc:
            self._results_page.clear_model_plots(f"Unable to compute evaluation plots: {exc}")
            return

        self._results_page.set_confusion_figure(plots.confusion_figure(conf_d))
        self._results_page.set_roc_figure(plots.roc_pr_figure([roc_d], [pr_d]))
        self._results_page.set_calibration_figure(plots.calibration_figure([cal_d]))
        self._last_eval_data = data

        # 2. Only compute the heavy learning curve when the Learning Curve tab is open (or use cache)
        cache_key = self._learning_cache_key(model, run, data)
        if cache_key in self._learning_cache:
            self._results_page.set_learning_figure(plots.learning_curve_figure(self._learning_cache[cache_key]))
        elif self._results_page.is_learning_tab_active():
            self._start_learning_curve(request_id, model, run, data, cache_key)
        else:
            self._results_page.clear_learning_plot("Open this tab to compute the learning curve.")

    def _learning_cache_key(self, model: Any, run: TrainingRun, data: GraspDataset) -> tuple[Any, ...]:
        model_key = self._active_record_id or id(model)
        return (model_key, run.model_name, run.feature_set, run.seed, run.cv_folds, len(data))

    def _ensure_learning_curve(self) -> None:
        model = self._last_model
        run = self._last_run
        data = self._last_eval_data
        if model is None or run is None or data is None:
            return
        cache_key = self._learning_cache_key(model, run, data)
        if cache_key in self._learning_cache:
            self._results_page.set_learning_figure(plots.learning_curve_figure(self._learning_cache[cache_key]))
            return
        self._start_learning_curve(self._plots_request_id, model, run, data, cache_key)

    def _start_learning_curve(
        self, request_id: int, model: Any, run: TrainingRun, data: GraspDataset, cache_key: tuple[Any, ...]
    ) -> None:
        if self._learning_running:
            self._learning_pending = True
            self._results_page.clear_learning_plot("Waiting for previous learning curve to finish...")
            return

        self._learning_running = True
        self._learning_pending = False
        self._results_page.clear_learning_plot("Computing learning curve...")

        def _compute_learning_curve():
            if isinstance(model, GraspClassifier):
                lc_model = model
            elif hasattr(model, "models") and model.models:
                first_sub = next(iter(model.models.values()))
                lc_model = (
                    first_sub
                    if isinstance(first_sub, GraspClassifier)
                    else create_model(run.model_name, seed=run.seed, feature_set=data.feature_set)
                )
            else:
                lc_model = create_model(run.model_name, seed=run.seed, feature_set=data.feature_set)
            return evaluation.learning(lc_model, data.X, data.y, seed=run.seed, folds=run.cv_folds)

        self._workers.start(
            _compute_learning_curve,
            on_finished=lambda lc_d, rid=request_id, ck=cache_key: self._on_learning_ready(rid, ck, lc_d),
            on_error=lambda exc, rid=request_id: self._on_learning_error(rid, exc),
        )

    def _on_learning_ready(self, request_id: int, cache_key: tuple[Any, ...], lc_data: Any) -> None:
        self._learning_running = False
        self._learning_cache[cache_key] = lc_data
        if request_id == self._plots_request_id:
            self._results_page.set_learning_figure(plots.learning_curve_figure(lc_data))
        if self._learning_pending:
            self._learning_pending = False
            if self._results_page.is_learning_tab_active():
                self._ensure_learning_curve()

    def _on_learning_error(self, request_id: int, exc: Exception) -> None:
        self._learning_running = False
        if request_id == self._plots_request_id:
            self._results_page.clear_learning_plot(f"Unable to compute learning curve: {exc}")
        if self._learning_pending:
            self._learning_pending = False
            if self._results_page.is_learning_tab_active():
                self._ensure_learning_curve()

    def _run_generalisation(self, holdout_by: str, model_choice: str) -> None:
        dataset_id = self._train_page.current_dataset_id()
        if not dataset_id:
            self._window.show_error("No training dataset is available.", "Dataset Error")
            return
        try:
            frame = self._load_frame(dataset_id, self._get_user())
        except AppError as exc:
            self._window.show_error(str(exc))
            return
        model_names = None if model_choice.startswith("All") else [model_choice]
        sid = self._session_id
        self._results_page.set_generalisation_busy(
            True,
            f"Running generalisation test (hold out by '{holdout_by}', model='{model_choice}')...",
        )

        self._workers.start(
            lambda: experiments.generalisation_test(frame, holdout_by, model_names=model_names),
            on_finished=lambda res, s=sid: self._on_generalisation_finished(s, res),
            on_error=lambda exc, s=sid: self._on_generalisation_error(s, exc),
        )

    def _on_generalisation_finished(self, session_id: int, result: Any) -> None:
        if session_id != self._session_id:
            return
        self._results_page.set_generalisation_busy(False, "Generalisation test complete.")
        if isinstance(result, pd.DataFrame):
            self._results_page.set_generalisation_table(result)

    def _on_generalisation_error(self, session_id: int, exc: Exception) -> None:
        if session_id != self._session_id:
            return
        self._results_page.set_generalisation_busy(False, f"Error: {exc}")
        self._window.show_error(str(exc), "Generalisation Test Error")

    # Bonus 2: Physics vs Learned vs Hybrid
    def _run_physics_comparison(self) -> None:
        if self._last_model is None or self._last_run is None or self._last_frame is None:
            self._window.show_error("Train a model on the Train & Models page first.")
            return

        frame = self._last_frame
        model = self._last_model
        run = self._last_run
        feature_set = FEATURE_SETS[run.feature_set]
        sid = self._session_id

        self._results_page.set_physics_busy(True, "Computing analytic (Ferrari-Canny / antipodal) vs learned vs hybrid...")
        self._workers.start(
            lambda: compare_scorers(
                frame, model, feature_set, pose=run.pose, seed=run.seed, test_size=run.test_size
            ),
            on_finished=lambda tbl, s=sid: self._on_physics_finished(s, tbl),
            on_error=lambda exc, s=sid: self._on_physics_error(s, exc),
        )

    def _on_physics_finished(self, session_id: int, table: pd.DataFrame) -> None:
        if session_id != self._session_id:
            return
        self._results_page.set_physics_busy(False, "Comparison complete (held-out test split).")
        self._results_page.set_physics_table(table)

    def _on_physics_error(self, session_id: int, exc: Exception) -> None:
        if session_id != self._session_id:
            return
        self._results_page.set_physics_busy(False, f"Comparison failed: {exc}")
        self._window.show_error(str(exc), "Physics Comparison Error")
