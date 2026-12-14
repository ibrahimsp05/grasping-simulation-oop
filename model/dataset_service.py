"""Named, owned grasp datasets: permission-checked CRUD, merging, and migration."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd

from config import MAX_NAME_LENGTH, SYSTEM_OWNER
from model.entities import DatasetInfo, MergeResult, Permission, ResourceType, User
from model.exceptions import NotFoundError, ValidationError
from model.ml.schema import FEATURE_COLUMNS, LABEL_COLUMN, PAIR_COLUMNS, PLANNED_PREFIX
from model.persistence.database import (
    ActivityLogRepository,
    DatasetRepository,
    GraspRepository,
    utc_now_iso,
)
from model.sharing_service import SharingService

REQUIRED_MERGE_COLUMNS = FEATURE_COLUMNS + PAIR_COLUMNS + [LABEL_COLUMN]
SOURCE_COLUMN = "source_dataset"
_DATASET = ResourceType.DATASET


class DatasetService:
    """All dataset operations, each checked against `SharingService` and audited."""

    def __init__(
        self,
        datasets: DatasetRepository,
        sharing: SharingService,
        logs: ActivityLogRepository,
    ) -> None:
        self._datasets = datasets
        self._sharing = sharing
        self._logs = logs

    # helpers
    @staticmethod
    def _clean_name(name: str) -> str:
        clean = " ".join(str(name or "").split())
        if not clean:
            raise ValidationError("Please give the dataset a name.")
        if len(clean) > MAX_NAME_LENGTH:
            raise ValidationError(f"Dataset names can be at most {MAX_NAME_LENGTH} characters.")
        return clean

    def _info(self, dataset_id: str) -> DatasetInfo:
        info = self._datasets.find(dataset_id)
        if info is None:  # only reached after a permission check passed, so no id probing
            raise NotFoundError(f"Dataset '{dataset_id}' not found.")
        return info

    def _log(self, actor: User, action: str, info: DatasetInfo, details: str, outcome: str = "ok") -> None:
        self._logs.log(
            actor.username,
            action,
            details,
            resource_type=_DATASET.value,
            resource_id=info.dataset_id,
            outcome=outcome,
        )

    # queries
    def permission(self, actor: User | None, dataset_id: str) -> Permission:
        return self._sharing.permission_for(actor, _DATASET, dataset_id)

    def list_accessible(self, actor: User | None) -> list[tuple[DatasetInfo, Permission]]:
        """Datasets the actor can read: own first, then shared, then bundled; newest first within each."""
        levels = self._sharing.accessible(actor, _DATASET)
        items = [(info, levels[info.dataset_id]) for info in self._datasets.list_all() if info.dataset_id in levels]
        items.sort(key=lambda item: item[0].created_at, reverse=True)
        items.sort(key=lambda item: (item[0].owner == SYSTEM_OWNER, -int(item[1])))
        return items

    def get(self, actor: User | None, dataset_id: str) -> tuple[DatasetInfo, Permission]:
        level = self._sharing.require(actor, _DATASET, dataset_id, Permission.READ, "view this dataset")
        return self._info(dataset_id), level

    def load(self, actor: User | None, dataset_id: str, audit: bool = True) -> pd.DataFrame:
        """The dataset's rows. Reads of someone else's dataset are audited (unless `audit=False`,
        used for background look-ups such as dashboard totals)."""
        info, _ = self.get(actor, dataset_id)
        frame = self._datasets.read_rows(dataset_id)
        if audit and info.owner.lower() != actor.username.lower():
            self._log(actor, "dataset_read", info, f"Opened {info.owner}'s dataset '{info.name}'.")
        return frame

    def combined_rows(self, actor: User | None, owned_only: bool = True) -> pd.DataFrame:
        """All rows the actor owns (or can read) in one frame, for summary statistics."""
        frames = [
            self._datasets.read_rows(info.dataset_id)
            for info, level in self.list_accessible(actor)
            if not owned_only or (level == Permission.OWNER and info.owner != SYSTEM_OWNER)
        ]
        frames = [f for f in frames if not f.empty]
        return pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()

    # changes
    def create(
        self,
        actor: User | None,
        name: str,
        rows: pd.DataFrame,
        parents: tuple[str, ...] = (),
        action: str = "dataset_created",
        details: str = "",
    ) -> DatasetInfo:
        if actor is None:
            raise ValidationError("Please sign in first.")
        info = DatasetInfo(
            dataset_id=self._datasets.new_id(),
            name=self._clean_name(name),
            owner=actor.username,
            created_at=utc_now_iso(),
            row_count=len(rows),
            parents=tuple(parents),
        )
        stored = self._datasets.add(info, rows.reset_index(drop=True))
        self._log(actor, action, stored, details or f"Created dataset '{stored.name}' with {len(rows)} rows.")
        return stored

    def append_rows(
        self,
        actor: User | None,
        dataset_id: str,
        rows: pd.DataFrame,
        action: str = "dataset_appended",
    ) -> DatasetInfo:
        self._sharing.require(actor, _DATASET, dataset_id, Permission.EDIT, "add grasps to this dataset")
        if rows is None or rows.empty:
            raise ValidationError("There are no rows to add.")
        existing = self._datasets.read_rows(dataset_id)
        combined = rows if existing.empty else pd.concat([existing, rows], ignore_index=True, sort=False)
        info = self._datasets.write_rows(dataset_id, combined)
        self._log(actor, action, info, f"Added {len(rows)} rows to '{info.name}' (now {info.row_count}).")
        return info

    def delete_rows(self, actor: User | None, dataset_id: str, positions: list[int]) -> int:
        """Remove rows by 0-based position. Needs edit access."""
        self._sharing.require(actor, _DATASET, dataset_id, Permission.EDIT, "delete rows from this dataset")
        existing = self._datasets.read_rows(dataset_id)
        valid = sorted({int(p) for p in positions if 0 <= int(p) < len(existing)})
        if not valid:
            raise ValidationError("Select at least one row to delete.")
        info = self._datasets.write_rows(dataset_id, existing.drop(index=existing.index[valid]))
        self._log(actor, "dataset_rows_deleted", info, f"Deleted {len(valid)} rows from '{info.name}'.")
        return len(valid)

    def rename(self, actor: User | None, dataset_id: str, new_name: str) -> DatasetInfo:
        self._sharing.require(actor, _DATASET, dataset_id, Permission.EDIT, "rename this dataset")
        old = self._info(dataset_id)
        info = self._datasets.update(replace(old, name=self._clean_name(new_name)))
        self._log(actor, "dataset_renamed", info, f"Renamed '{old.name}' to '{info.name}'.")
        return info

    def delete_dataset(self, actor: User | None, dataset_id: str) -> None:
        self._sharing.require(actor, _DATASET, dataset_id, Permission.OWNER, "delete this dataset")
        info = self._info(dataset_id)
        self._datasets.delete(dataset_id)
        revoked = self._sharing.remove_resource(_DATASET, dataset_id)
        self._log(actor, "dataset_deleted", info,
                  f"Deleted dataset '{info.name}' ({info.row_count} rows, {revoked} shares removed).")

    # merging
    def merge(
        self,
        actor: User | None,
        source_ids: list[str],
        name: str = "",
        target_id: str | None = None,
        drop_duplicates: bool = True,
        rebalance: bool = False,
        seed: int = 0,
    ) -> MergeResult:
        """Combine datasets the actor can read into a new dataset, or into one they can edit.

        Every source needs READ; an existing target needs EDIT. All inputs must have
        the pose, gripper/object and label columns; other columns are unioned.
        Each row keeps a `source_dataset` column saying where it came from.
        """
        ids = [str(i) for i in dict.fromkeys(source_ids or []) if str(i) != str(target_id or "")]
        min_sources = 1 if target_id else 2
        if len(ids) < min_sources:
            raise ValidationError(
                "Pick at least one dataset to merge into the target." if target_id
                else "Pick at least two datasets to merge."
            )
        if target_id:
            self._sharing.require(actor, _DATASET, target_id, Permission.EDIT, "merge into this dataset")
        for sid in ids:
            self._sharing.require(actor, _DATASET, sid, Permission.READ, "merge this dataset")
        if not target_id:
            name = self._clean_name(name)

        parts = []
        for did in ([target_id] if target_id else []) + ids:
            info = self._info(did)
            rows = self._datasets.read_rows(did)
            missing = [c for c in REQUIRED_MERGE_COLUMNS if c not in rows.columns]
            if missing:
                raise ValidationError(
                    f"Dataset '{info.name}' cannot be merged: it is missing the columns {missing}."
                )
            rows = rows.copy()
            if SOURCE_COLUMN in rows.columns:
                rows[SOURCE_COLUMN] = rows[SOURCE_COLUMN].fillna(did)
            else:
                rows[SOURCE_COLUMN] = did
            parts.append(rows)

        combined = pd.concat(parts, ignore_index=True, sort=False)
        rows_in = len(combined)
        if drop_duplicates:
            key = REQUIRED_MERGE_COLUMNS + [c for c in combined.columns if c.startswith(PLANNED_PREFIX)]
            combined = combined.drop_duplicates(subset=key, keep="first")
        duplicates = rows_in - len(combined)
        if rebalance:
            combined = self._balance(combined, seed)
        if combined.empty:
            raise ValidationError("The merge would produce an empty dataset.")
        combined = combined.reset_index(drop=True)

        summary = f"{rows_in} rows in, {duplicates} duplicates dropped, {len(combined)} rows out"
        if target_id:
            written = self._datasets.write_rows(target_id, combined)
            info = self._datasets.update(
                replace(written, parents=tuple(dict.fromkeys(written.parents + tuple(ids))))
            )
            self._log(actor, "dataset_merged", info, f"Merged {ids} into '{info.name}': {summary}.")
        else:
            info = self.create(actor, name, combined, parents=tuple(ids), action="dataset_merged",
                               details=f"Merged {ids} into new dataset '{name}': {summary}.")
        # Also file the event under each source, so owners see where their data went
        for sid in ids:
            source = self._info(sid)
            self._log(actor, "dataset_merged_from", source,
                      f"Rows of '{source.name}' were merged into '{info.name}' ({info.dataset_id}).")
        return MergeResult(dataset=info, rows_in=rows_in, duplicates_dropped=duplicates, rows_out=len(combined))

    @staticmethod
    def _balance(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
        """Equal successes and failures within each gripper/object pair, keeping every column.
        Pairs that only have one class are dropped (they cannot be balanced)."""
        parts = []
        for _, group in frame.groupby(PAIR_COLUMNS):
            counts = group[LABEL_COLUMN].value_counts()
            if len(counts) < 2:
                continue
            n = int(counts.min())
            parts += [g.sample(n=n, random_state=seed) for _, g in group.groupby(LABEL_COLUMN)]
        if not parts:
            raise ValidationError("Cannot rebalance: no gripper/object pair has both successes and failures.")
        return pd.concat(parts).sort_index()

    # one-off setup
    def migrate_legacy(self, grasps: GraspRepository, bundled_dir: Path | None = None) -> list[DatasetInfo]:
        """Move old ``grasps.csv`` rows into one dataset per user, and register bundled
        CSVs in `bundled_dir` as read-for-everyone datasets. Safe to call on every start."""
        created: list[DatasetInfo] = []
        if grasps.has_records():
            frame = grasps.load_all()
            owners = frame["created_by"].fillna(SYSTEM_OWNER).astype(str) if "created_by" in frame else None
            groups = frame.groupby(owners) if owners is not None else [(SYSTEM_OWNER, frame)]
            for owner, part in groups:
                created.append(self._register(owner, f"{owner} grasps (migrated)", part))
            grasps.archive()

        if bundled_dir is not None and Path(bundled_dir).exists():
            known = {d.name for d in self._datasets.list_all() if d.owner == SYSTEM_OWNER}
            for csv_path in sorted(Path(bundled_dir).glob("*.csv")):
                if csv_path.name in known:
                    continue
                try:
                    rows = pd.read_csv(csv_path)
                except Exception:
                    continue
                if LABEL_COLUMN in rows.columns:
                    created.append(self._register(SYSTEM_OWNER, csv_path.name, rows))

        for info in created:
            self._logs.log(SYSTEM_OWNER, "dataset_migrated",
                           f"Registered '{info.name}' ({info.row_count} rows) for {info.owner}.",
                           resource_type=_DATASET.value, resource_id=info.dataset_id)
        return created

    def _register(self, owner: str, name: str, rows: pd.DataFrame) -> DatasetInfo:
        info = DatasetInfo(
            dataset_id=self._datasets.new_id(),
            name=name[:MAX_NAME_LENGTH],
            owner=owner,
            created_at=utc_now_iso(),
            row_count=len(rows),
        )
        return self._datasets.add(info, rows.reset_index(drop=True))
