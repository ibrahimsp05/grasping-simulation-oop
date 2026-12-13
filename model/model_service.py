"""Permission-checked access to trained models, including models shared by other users."""

from __future__ import annotations

from dataclasses import replace

from config import MAX_NAME_LENGTH
from model.entities import Permission, ResourceType, User
from model.exceptions import ValidationError
from model.ml.classifiers import GraspPredictor
from model.ml.model_store import ModelRecord, ModelStore
from model.persistence.database import ActivityLogRepository
from model.sharing_service import SharingService

_MODEL = ResourceType.MODEL
MAX_NOTES_LENGTH = 2000


class ModelService:
    """Saves, lists, loads, annotates and deletes models, enforcing sharing permissions.

    READ: list, load (train page, plots, live test, reproduce).
    EDIT: rename, edit notes.
    OWNER: delete, share.
    """

    def __init__(self, store: ModelStore, sharing: SharingService, logs: ActivityLogRepository) -> None:
        self._store = store
        self._sharing = sharing
        self._logs = logs

    def _log(self, actor: User, action: str, record: ModelRecord, details: str) -> None:
        self._logs.log(actor.username, action, details, resource_type=_MODEL.value, resource_id=record.record_id)

    def permission(self, actor: User | None, record_id: str) -> Permission:
        return self._sharing.permission_for(actor, _MODEL, record_id)

    def list_accessible(self, actor: User | None) -> list[tuple[ModelRecord, Permission]]:
        """Models the actor can read, newest first (own and shared alike)."""
        levels = self._sharing.accessible(actor, _MODEL)
        return [(r, levels[r.record_id]) for r in self._store.list_all() if r.record_id in levels]

    def records(self, actor: User | None) -> list[ModelRecord]:
        return [record for record, _ in self.list_accessible(actor)]

    def get(self, actor: User | None, record_id: str) -> tuple[ModelRecord, Permission]:
        level = self._sharing.require(actor, _MODEL, record_id, Permission.READ, "use this model")
        return self._store.find(record_id), level

    def save(self, actor: User | None, model: GraspPredictor, result) -> ModelRecord:
        if actor is None:
            raise ValidationError("Please sign in first.")
        record = self._store.save(model, result, owner=actor.username)
        self._log(actor, "save_model", record, f"Saved model '{record.record_id}' ({record.model_name}).")
        return record

    def load(self, actor: User | None, record_id: str, audit: bool = True) -> GraspPredictor:
        record, _ = self.get(actor, record_id)
        model = self._store.load_by_id(record_id)
        if audit and record.owner.lower() != actor.username.lower():
            self._log(actor, "model_loaded", record, f"Loaded {record.owner}'s model {record.label}.")
        return model

    def rename(self, actor: User | None, record_id: str, new_name: str) -> ModelRecord:
        self._sharing.require(actor, _MODEL, record_id, Permission.EDIT, "rename this model")
        clean = " ".join(str(new_name or "").split())
        if len(clean) > MAX_NAME_LENGTH:
            raise ValidationError(f"Model names can be at most {MAX_NAME_LENGTH} characters.")
        old = self._store.find(record_id)
        record = self._store.update_record(replace(old, display_name=clean))
        self._log(actor, "model_renamed", record, f"Renamed model '{old.label}' to '{record.label}'.")
        return record

    def update_notes(self, actor: User | None, record_id: str, notes: str) -> ModelRecord:
        self._sharing.require(actor, _MODEL, record_id, Permission.EDIT, "edit this model's notes")
        text = str(notes or "").strip()
        if len(text) > MAX_NOTES_LENGTH:
            raise ValidationError(f"Notes can be at most {MAX_NOTES_LENGTH} characters.")
        record = self._store.update_record(replace(self._store.find(record_id), notes=text))
        self._log(actor, "model_notes_updated", record, f"Updated notes of model {record.label}.")
        return record

    def delete(self, actor: User | None, record_id: str) -> None:
        self._sharing.require(actor, _MODEL, record_id, Permission.OWNER, "delete this model")
        record = self._store.find(record_id)
        self._store.delete(record_id, record.owner)
        revoked = self._sharing.remove_resource(_MODEL, record_id)
        self._log(actor, "delete_model", record, f"Deleted model {record.label} ({revoked} shares removed).")
