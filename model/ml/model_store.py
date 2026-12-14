"""Saving, listing and loading trained models, each owned by one user.

ModelStore is the interface the controller uses ("save this model for the
logged-in user", "list my models", "load model X"). FileModelStore is a
working implementation using files; the persistence layer can add an
SQLite-backed ModelStore with the same methods without changing callers.

Ownership rule: the owner-checked methods (`list_for`, `load`, `delete`) only
work on the caller's own models. The unchecked id-level methods (`find`,
`list_all`, `load_by_id`, `update_record`) exist for `model.model_service.ModelService`,
which applies the sharing permissions before calling them.
"""

from __future__ import annotations

import json
import uuid
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import joblib

from .classifiers import GraspPredictor


class ModelAccessError(PermissionError):
    """A user asked for a model that does not exist or that they do not own."""


@dataclass(frozen=True)
class ModelRecord:
    """What the GUI shows in the 'trained models' list."""

    record_id: str
    owner: str
    model_name: str
    feature_set: str
    trained_at: str
    cv_accuracy: float
    test_accuracy: float
    dataset_fingerprint: str
    details: dict  # the full TrainingResult / PerPairResult as a dict
    display_name: str = ""  # optional label set by the owner or an editor
    notes: str = ""

    @property
    def label(self) -> str:
        return self.display_name or self.record_id


class ModelStore(ABC):
    """Persistence interface for trained models."""

    @abstractmethod
    def save(self, model: GraspPredictor, result, owner: str) -> ModelRecord:
        """Store a fitted model and its training result for `owner`."""

    @abstractmethod
    def list_for(self, owner: str) -> list[ModelRecord]:
        """The owner's models, newest first."""

    @abstractmethod
    def load(self, record_id: str, owner: str) -> GraspPredictor:
        """The fitted model, if `owner` owns it."""

    @abstractmethod
    def delete(self, record_id: str, owner: str) -> None:
        """Remove the model, if `owner` owns it."""

    @abstractmethod
    def find(self, record_id: str) -> ModelRecord | None:
        """The record with this id, whoever owns it (no access check)."""

    @abstractmethod
    def list_all(self) -> list[ModelRecord]:
        """Every stored record, newest first (no access check)."""

    @abstractmethod
    def load_by_id(self, record_id: str) -> GraspPredictor:
        """The fitted model with this id (no access check)."""

    @abstractmethod
    def update_record(self, record: ModelRecord) -> ModelRecord:
        """Persist changed metadata (display name, notes) of an existing record."""

    @staticmethod
    def _check_owner(owner: str) -> None:
        if not owner or not str(owner).strip():
            raise ModelAccessError("A logged-in user is required")


class FileModelStore(ModelStore):
    """Models as joblib files plus one JSON index, in a folder.

    Paths are built from generated ids only, never from user input.
    """

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self._index_path = self.folder / "index.json"

    def _read_index(self) -> dict[str, dict]:
        if not self._index_path.exists():
            return {}
        try:
            return json.loads(self._index_path.read_text())
        except json.JSONDecodeError as exc:
            raise OSError(f"Model index {self._index_path} is corrupted: {exc}") from exc

    def _write_index(self, index: dict) -> None:
        tmp = self._index_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(index, indent=2, default=str))
        tmp.replace(self._index_path)  # atomic, so a crash cannot half-write the index

    def _owned(self, record_id: str, owner: str) -> dict:
        self._check_owner(owner)
        entry = self._read_index().get(record_id)
        if entry is None or entry["owner"] != owner:
            # Same message either way, so users cannot probe for other users' ids.
            raise ModelAccessError(f"No model '{record_id}' for user '{owner}'")
        return entry

    def save(self, model, result, owner) -> ModelRecord:
        self._check_owner(owner)
        result = replace(result, owner=owner)
        record_id = uuid.uuid4().hex[:12]
        joblib.dump(model, self.folder / f"{record_id}.joblib")
        record = ModelRecord(
            record_id=record_id,
            owner=owner,
            model_name=result.model_name,
            feature_set=result.feature_set,
            trained_at=result.trained_at,
            cv_accuracy=result.cv_accuracy_mean,
            test_accuracy=result.test_accuracy,
            dataset_fingerprint=result.dataset_fingerprint,
            details=json.loads(json.dumps(asdict(result), default=str)),
        )
        index = self._read_index()
        index[record_id] = asdict(record)
        self._write_index(index)
        return record

    def list_for(self, owner) -> list[ModelRecord]:
        self._check_owner(owner)
        records = [ModelRecord(**e) for e in self._read_index().values() if e["owner"] == owner]
        return sorted(records, key=lambda r: r.trained_at, reverse=True)

    def load(self, record_id, owner) -> GraspPredictor:
        self._owned(record_id, owner)
        return joblib.load(self.folder / f"{record_id}.joblib")

    def delete(self, record_id, owner) -> None:
        self._owned(record_id, owner)
        index = self._read_index()
        index.pop(record_id)
        self._write_index(index)
        (self.folder / f"{record_id}.joblib").unlink(missing_ok=True)

    def find(self, record_id) -> ModelRecord | None:
        entry = self._read_index().get(str(record_id))
        return ModelRecord(**entry) if entry is not None else None

    def list_all(self) -> list[ModelRecord]:
        records = [ModelRecord(**e) for e in self._read_index().values()]
        return sorted(records, key=lambda r: r.trained_at, reverse=True)

    def load_by_id(self, record_id) -> GraspPredictor:
        if self.find(record_id) is None:
            raise ModelAccessError(f"No model '{record_id}'")
        return joblib.load(self.folder / f"{record_id}.joblib")

    def update_record(self, record: ModelRecord) -> ModelRecord:
        index = self._read_index()
        if record.record_id not in index:
            raise ModelAccessError(f"No model '{record.record_id}'")
        index[record.record_id] = asdict(record)
        self._write_index(index)
        return record
