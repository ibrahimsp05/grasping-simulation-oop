"""Controller for the Sharing & Merge page."""

from __future__ import annotations

from typing import Callable

from PyQt6.QtCore import QObject

from controller.formatting import dataset_choices, owner_text
from model.auth_service import AuthService
from model.dataset_service import DatasetService
from model.entities import Permission, ResourceType, User
from model.exceptions import AppError
from model.model_service import ModelService
from model.sharing_service import SharingService
from view.main_window import MainWindow
from view.pages.sharing_page import ResourceRow, SharingPage


class SharingController(QObject):
    """Turns page requests into permission-checked Model calls and refreshes the page."""

    def __init__(
        self,
        window: MainWindow,
        page: SharingPage,
        auth: AuthService,
        sharing: SharingService,
        datasets: DatasetService,
        models: ModelService,
        get_user: Callable[[], User | None],
        on_data_updated: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(window)
        self._window = window
        self._page = page
        self._auth = auth
        self._sharing = sharing
        self._datasets = datasets
        self._models = models
        self._get_user = get_user
        self._on_data_updated = on_data_updated

        page.refresh_requested.connect(self.refresh)
        page.resource_selected.connect(self._show_shares)
        page.share_requested.connect(self._share)
        page.revoke_requested.connect(self._revoke)
        page.rename_requested.connect(self._rename)
        page.notes_requested.connect(self._update_notes)
        page.merge_requested.connect(self._merge)

    def _run(self, title: str, action: Callable[[User], object]) -> object | None:
        """Call a Model action for the signed-in user; report AppErrors instead of raising."""
        user = self._get_user()
        if user is None:
            return None
        try:
            return action(user)
        except AppError as exc:
            self._window.show_error(str(exc), title)
            return None

    def _shared_with(self, user: User, rtype: ResourceType, rid: str, level: Permission) -> str:
        if level < Permission.OWNER:
            return "-"
        names = [s.grantee for s in self._sharing.shares_for(user, rtype, rid)]
        return ", ".join(names) if names else "nobody"

    # refresh
    def refresh(self) -> None:
        def _load(user: User) -> bool:
            datasets = self._datasets.list_accessible(user)
            models = self._models.list_accessible(user)
            self._page.set_users(self._auth.list_share_targets(user))
            self._page.set_rows("dataset", [
                ResourceRow(
                    resource_id=info.dataset_id,
                    name=info.name,
                    cells=[info.name, owner_text(info.owner, user), level.label, str(info.row_count),
                           self._shared_with(user, ResourceType.DATASET, info.dataset_id, level)],
                    can_edit=level >= Permission.EDIT,
                    is_owner=level >= Permission.OWNER,
                )
                for info, level in datasets
            ])
            self._page.set_rows("model", [
                ResourceRow(
                    resource_id=rec.record_id,
                    name=rec.label,
                    cells=[rec.label, rec.model_name, owner_text(rec.owner, user), level.label,
                           f"{rec.test_accuracy:.1%}" if rec.test_accuracy is not None else "-",
                           self._shared_with(user, ResourceType.MODEL, rec.record_id, level)],
                    can_edit=level >= Permission.EDIT,
                    is_owner=level >= Permission.OWNER,
                    notes=rec.notes,
                )
                for rec, level in models
            ])
            self._page.set_merge_targets(dataset_choices(datasets, user, Permission.EDIT))
            return True

        self._run("Sharing Error", _load)

    def _show_shares(self, rtype: str, rid: str) -> None:
        user = self._get_user()
        if user is None or self._sharing.permission_for(user, ResourceType(rtype), rid) < Permission.OWNER:
            self._page.set_shares(rtype, [])
            return
        shares = self._run("Sharing Error", lambda u: self._sharing.shares_for(u, ResourceType(rtype), rid)) or []
        self._page.set_shares(rtype, [(s.grantee, s.permission.label, s.granted_by, s.granted_at) for s in shares])

    def _changed(self, message: str = "") -> None:
        self.refresh()
        if message:
            self._window.statusBar().showMessage(message, 6000)
        if self._on_data_updated:
            self._on_data_updated()

    # actions
    def _share(self, rtype: str, rid: str, grantee: str, level: str) -> None:
        share = self._run("Share Failed", lambda u: self._sharing.share(u, ResourceType(rtype), rid, grantee, level))
        if share is not None:
            self._changed(f"{share.grantee} now has '{share.permission.label}' access.")

    def _revoke(self, rtype: str, rid: str, grantee: str) -> None:
        if not self._window.confirm(f"Remove {grantee}'s access?", "Revoke Access"):
            return
        if self._run("Revoke Failed", lambda u: self._sharing.revoke(u, ResourceType(rtype), rid, grantee) or True):
            self._changed(f"Revoked {grantee}'s access.")

    def _rename(self, rtype: str, rid: str, name: str) -> None:
        if ResourceType(rtype) is ResourceType.DATASET:
            done = self._run("Rename Failed", lambda u: self._datasets.rename(u, rid, name))
        else:
            done = self._run("Rename Failed", lambda u: self._models.rename(u, rid, name))
        if done is not None:
            self._changed("Renamed.")

    def _update_notes(self, rid: str, notes: str) -> None:
        if self._run("Save Notes Failed", lambda u: self._models.update_notes(u, rid, notes)) is not None:
            self._changed("Notes saved.")

    def _merge(self, params: dict) -> None:
        count = len(params.get("source_ids", []))
        target = "the selected dataset" if params.get("target_id") else f"a new dataset '{params.get('name')}'"
        if not self._window.confirm(f"Merge {count} dataset(s) into {target}?", "Merge Datasets"):
            return
        result = self._run("Merge Failed", lambda u: self._datasets.merge(
            u,
            params.get("source_ids", []),
            name=params.get("name", ""),
            target_id=params.get("target_id"),
            drop_duplicates=bool(params.get("drop_duplicates", True)),
            rebalance=bool(params.get("rebalance", False)),
        ))
        if result is None:
            return
        message = (
            f"Merged into '{result.dataset.name}': {result.rows_in} rows in, "
            f"{result.duplicates_dropped} duplicates dropped, {result.rows_out} rows kept."
        )
        self._page.set_merge_status(message)
        self._changed(message)
