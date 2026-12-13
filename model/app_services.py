"""Builds the whole Model layer from a storage folder (used by main.py and the tests).

Keeping the wiring in one place means the GUI and the test-suite always use the
same object graph, and swapping a layer (e.g. an SQLite repository or another
ModelStore) is a change here only.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from model.audit_service import AuditService
from model.auth_service import AuthService
from model.dataset_service import DatasetService
from model.grasp_service import GraspService
from model.ml import FileModelStore
from model.model_service import ModelService
from model.persistence import (
    ActivityLogRepository,
    CsvDatabase,
    DatasetRepository,
    GraspRepository,
    ReportRepository,
    ShareRepository,
    UserRepository,
)
from model.report_service import ReportService
from model.sharing_service import DatasetResourceProvider, ModelResourceProvider, SharingService


@dataclass(frozen=True)
class AppServices:
    """Every Model-layer service and repository the application uses."""

    db: CsvDatabase
    users: UserRepository
    logs: ActivityLogRepository
    shares: ShareRepository
    dataset_repo: DatasetRepository
    legacy_grasps: GraspRepository
    store: FileModelStore
    auth: AuthService
    sharing: SharingService
    datasets: DatasetService
    grasps: GraspService
    models: ModelService
    audit: AuditService
    reports: ReportService


def build_services(storage_dir: str | Path, models_dir: str | Path | None = None) -> AppServices:
    """Create repositories and services on top of CSV files in `storage_dir`."""
    storage_dir = Path(storage_dir)
    db = CsvDatabase(storage_dir)
    users = UserRepository(db)
    logs = ActivityLogRepository(db)
    shares = ShareRepository(db)
    dataset_repo = DatasetRepository(db)
    store = FileModelStore(models_dir or storage_dir / "models")

    sharing = SharingService(
        users, shares, logs,
        providers=[DatasetResourceProvider(dataset_repo), ModelResourceProvider(store)],
    )
    datasets = DatasetService(dataset_repo, sharing, logs)
    models = ModelService(store, sharing, logs)
    audit = AuditService(logs, sharing)
    return AppServices(
        db=db,
        users=users,
        logs=logs,
        shares=shares,
        dataset_repo=dataset_repo,
        legacy_grasps=GraspRepository(db),
        store=store,
        auth=AuthService(users, logs, shares),
        sharing=sharing,
        datasets=datasets,
        grasps=GraspService(datasets, logs),
        models=models,
        audit=audit,
        reports=ReportService(datasets, models, audit, logs, users, ReportRepository(db)),
    )
