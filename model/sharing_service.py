"""Permission-checked sharing of datasets and trained models between users.

`SharingService` is the single place that decides what a user may do with a
resource. It is written once for every resource type: each type plugs in a
`ResourceProvider` subclass that only knows how to look up owners, so adding
a new shareable type means adding one provider, not copying the rules.

Rules (see `Permission`):
- admins and the owner have OWNER on a resource;
- datasets owned by ``SYSTEM_OWNER`` (bundled data) are READ for everyone;
- a grantee has exactly the level stored in their share;
- everyone else has NONE.

A missing resource and a forbidden one produce the same error message, so
users cannot probe for other users' ids. Every denial is written to the audit
log with ``outcome="denied"``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable

from config import SYSTEM_OWNER
from model.entities import Permission, ResourceType, Share, User
from model.exceptions import NotFoundError, PermissionDeniedError, ValidationError
from model.ml.model_store import ModelStore
from model.persistence.database import (
    ActivityLogRepository,
    DatasetRepository,
    ShareRepository,
    UserRepository,
    utc_now_iso,
)


class ResourceProvider(ABC):
    """Looks up ownership for one kind of shareable resource."""

    @property
    @abstractmethod
    def resource_type(self) -> ResourceType:
        """The kind of resource this provider handles."""

    @abstractmethod
    def owners(self) -> dict[str, str]:
        """Map of every resource id to its owner's username."""

    @abstractmethod
    def describe(self, resource_id: str) -> str:
        """Short human-readable name of the resource for messages and logs."""

    def owner_of(self, resource_id: str) -> str | None:
        """The owner's username, or None if the resource does not exist."""
        return self.owners().get(str(resource_id))


class DatasetResourceProvider(ResourceProvider):
    """Datasets indexed in ``datasets.csv``."""

    def __init__(self, datasets: DatasetRepository) -> None:
        self._datasets = datasets

    @property
    def resource_type(self) -> ResourceType:
        return ResourceType.DATASET

    def owners(self) -> dict[str, str]:
        return {d.dataset_id: d.owner for d in self._datasets.list_all()}

    def owner_of(self, resource_id: str) -> str | None:
        info = self._datasets.find(resource_id)
        return info.owner if info else None

    def describe(self, resource_id: str) -> str:
        info = self._datasets.find(resource_id)
        return f"'{info.name}'" if info else f"'{resource_id}'"


class ModelResourceProvider(ResourceProvider):
    """Trained models kept in a `ModelStore`."""

    def __init__(self, store: ModelStore) -> None:
        self._store = store

    @property
    def resource_type(self) -> ResourceType:
        return ResourceType.MODEL

    def owners(self) -> dict[str, str]:
        return {r.record_id: r.owner for r in self._store.list_all()}

    def owner_of(self, resource_id: str) -> str | None:
        record = self._store.find(resource_id)
        return record.owner if record else None

    def describe(self, resource_id: str) -> str:
        record = self._store.find(resource_id)
        return f"'{record.label}' ({record.model_name})" if record else f"'{resource_id}'"


class SharingService:
    """Computes permissions, enforces them, and manages share grants."""

    def __init__(
        self,
        users: UserRepository,
        shares: ShareRepository,
        logs: ActivityLogRepository,
        providers: Iterable[ResourceProvider],
    ) -> None:
        self._users = users
        self._shares = shares
        self._logs = logs
        self._providers = {p.resource_type: p for p in providers}

    def _provider(self, rtype: ResourceType) -> ResourceProvider:
        try:
            return self._providers[ResourceType(rtype)]
        except (KeyError, ValueError) as exc:
            raise ValidationError(f"Unknown resource type '{rtype}'.") from exc

    @staticmethod
    def _same_user(a: str, b: str) -> bool:
        return str(a).strip().lower() == str(b).strip().lower()

    # permission checks
    def permission_for(self, actor: User | None, rtype: ResourceType, rid: str) -> Permission:
        """The actor's access level on one resource."""
        if actor is None:
            return Permission.NONE
        owner = self._provider(rtype).owner_of(rid)
        if owner is None:
            return Permission.NONE
        if actor.is_admin or self._same_user(owner, actor.username):
            return Permission.OWNER
        share = self._shares.find(rtype, rid, actor.username)
        granted = share.permission if share else Permission.NONE
        if owner == SYSTEM_OWNER:
            granted = max(granted, Permission.READ)
        return granted

    def require(
        self,
        actor: User | None,
        rtype: ResourceType,
        rid: str,
        needed: Permission,
        action: str,
    ) -> Permission:
        """Return the actor's level if it is at least `needed`; otherwise log and raise."""
        if actor is None:
            raise PermissionDeniedError("Please sign in first.")
        level = self.permission_for(actor, rtype, rid)
        if level >= needed:
            return level
        rtype = ResourceType(rtype)
        self._logs.log(
            actor.username,
            "access_denied",
            f"Tried to {action}; needs '{needed.label}', had '{level.label}'.",
            resource_type=rtype.value,
            resource_id=str(rid),
            outcome="denied",
        )
        if level == Permission.NONE:
            raise PermissionDeniedError(
                f"The {rtype.value} '{rid}' was not found, or you do not have access to it."
            )
        raise PermissionDeniedError(
            f"You have '{level.label}' access to this {rtype.value}. "
            f"To {action} you need '{needed.label}' access; ask the owner to change your permission."
        )

    def accessible(self, actor: User | None, rtype: ResourceType) -> dict[str, Permission]:
        """Every resource of this type the actor can at least read, with their level."""
        if actor is None:
            return {}
        owners = self._provider(rtype).owners()
        if actor.is_admin:
            return {rid: Permission.OWNER for rid in owners}
        levels: dict[str, Permission] = {}
        for rid, owner in owners.items():
            if self._same_user(owner, actor.username):
                levels[rid] = Permission.OWNER
            elif owner == SYSTEM_OWNER:
                levels[rid] = Permission.READ
        for share in self._shares.for_grantee(actor.username, rtype):
            if share.resource_id in owners and share.permission > levels.get(share.resource_id, Permission.NONE):
                levels[share.resource_id] = share.permission
        return levels

    def owned_ids(self, actor: User) -> set[str]:
        """Ids of every resource (of any type) the actor personally owns."""
        return {
            rid
            for provider in self._providers.values()
            for rid, owner in provider.owners().items()
            if self._same_user(owner, actor.username)
        }

    # grants
    def share(
        self,
        actor: User | None,
        rtype: ResourceType,
        rid: str,
        grantee: str,
        permission: Permission | str | int,
    ) -> Share:
        """Give (or change) `grantee`'s access. Only the owner or an admin may share."""
        rtype = ResourceType(rtype)
        self.require(actor, rtype, rid, Permission.OWNER, f"share this {rtype.value}")
        try:
            level = Permission.parse(permission)
        except (KeyError, ValueError) as exc:
            raise ValidationError(f"Unknown permission '{permission}'.") from exc
        if level not in Permission.grantable():
            raise ValidationError("You can share as 'Read-only' or 'Can edit' only.")

        target = self._users.find_by_username(grantee or "")
        if target is None or not target.active:
            raise ValidationError(f"There is no active user called '{grantee}'.")
        owner = self._provider(rtype).owner_of(rid)
        if self._same_user(target.username, actor.username) or self._same_user(target.username, owner or ""):
            raise ValidationError("The owner already has full access; choose another user.")

        share = Share(
            resource_type=rtype,
            resource_id=str(rid),
            grantee=target.username,
            permission=level,
            granted_by=actor.username,
            granted_at=utc_now_iso(),
        )
        created = self._shares.upsert(share)
        self._logs.log(
            actor.username,
            "share_granted" if created else "share_changed",
            f"Gave {target.username} '{level.label}' access to {self._provider(rtype).describe(rid)}.",
            resource_type=rtype.value,
            resource_id=str(rid),
        )
        return share

    def revoke(self, actor: User | None, rtype: ResourceType, rid: str, grantee: str) -> None:
        """Remove `grantee`'s access. Only the owner or an admin may revoke."""
        rtype = ResourceType(rtype)
        self.require(actor, rtype, rid, Permission.OWNER, f"revoke access to this {rtype.value}")
        if not self._shares.delete(rtype, rid, grantee):
            raise NotFoundError(f"'{grantee}' has no access to revoke.")
        self._logs.log(
            actor.username,
            "share_revoked",
            f"Revoked {grantee}'s access to {self._provider(rtype).describe(rid)}.",
            resource_type=rtype.value,
            resource_id=str(rid),
        )

    def shares_for(self, actor: User | None, rtype: ResourceType, rid: str) -> list[Share]:
        """Who the resource is shared with. Only the owner or an admin may see this."""
        rtype = ResourceType(rtype)
        self.require(actor, rtype, rid, Permission.OWNER, f"see who can access this {rtype.value}")
        return sorted(self._shares.for_resource(rtype, rid), key=lambda s: s.grantee.lower())

    def remove_resource(self, rtype: ResourceType, rid: str) -> int:
        """Drop every grant on a resource that has been deleted."""
        return self._shares.delete_for_resource(rtype, rid)
