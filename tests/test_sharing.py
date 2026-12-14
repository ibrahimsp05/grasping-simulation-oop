"""Sharing with permissions, dataset merging, and audit-trail visibility (Model layer, no Qt)."""

from __future__ import annotations

import pandas as pd
import pytest

from model.entities import Permission, ResourceType
from model.exceptions import NotFoundError, PermissionDeniedError, ValidationError
from model.ml import GraspDataset, ModelTrainer, create_model
from model.ml.synthetic import make_synthetic_grasps

DS = ResourceType.DATASET
MODEL = ResourceType.MODEL


def _grasps(n: int = 8, gripper: str = "robotiq", obj: str = "cube", offset: float = 0.0) -> pd.DataFrame:
    """n rows, half successes, distinct poses unless the same offset is reused."""
    return pd.DataFrame({
        "x": [offset + i * 0.01 for i in range(n)],
        "y": 0.0, "z": 0.1, "roll": 0.0, "pitch": 0.0, "yaw": 0.0,
        "gripper": gripper, "object": obj,
        "success": [i % 2 for i in range(n)],
    })


@pytest.fixture
def alice_ds(app, people):
    return app.datasets.create(people.alice, "alice data", _grasps())


def _trained():
    data = GraspDataset(make_synthetic_grasps(n=120)).balanced()
    return ModelTrainer(cv_folds=3).train(create_model("knn"), data.split())


# permission levels
def test_read_share_allows_viewing_but_not_editing(app, people, alice_ds):
    app.sharing.share(people.alice, DS, alice_ds.dataset_id, "bob", Permission.READ)

    assert app.datasets.permission(people.bob, alice_ds.dataset_id) == Permission.READ
    assert len(app.datasets.load(people.bob, alice_ds.dataset_id)) == 8
    with pytest.raises(PermissionDeniedError, match="Read-only"):
        app.datasets.append_rows(people.bob, alice_ds.dataset_id, _grasps(2, offset=5))
    with pytest.raises(PermissionDeniedError):
        app.sharing.share(people.bob, DS, alice_ds.dataset_id, "carol", Permission.READ)
    with pytest.raises(PermissionDeniedError):
        app.datasets.delete_dataset(people.bob, alice_ds.dataset_id)


def test_edit_share_allows_changes_but_not_delete_or_reshare(app, people, alice_ds):
    app.sharing.share(people.alice, DS, alice_ds.dataset_id, "bob", "edit")

    info = app.datasets.append_rows(people.bob, alice_ds.dataset_id, _grasps(2, offset=5))
    assert info.row_count == 10
    assert app.datasets.rename(people.bob, alice_ds.dataset_id, "shared data").name == "shared data"
    assert app.datasets.delete_rows(people.bob, alice_ds.dataset_id, [0, 1]) == 2
    with pytest.raises(PermissionDeniedError):
        app.datasets.delete_dataset(people.bob, alice_ds.dataset_id)
    with pytest.raises(PermissionDeniedError):
        app.sharing.shares_for(people.bob, DS, alice_ds.dataset_id)


def test_changing_and_revoking_a_share(app, people, alice_ds):
    app.sharing.share(people.alice, DS, alice_ds.dataset_id, "bob", Permission.EDIT)
    app.sharing.share(people.alice, DS, alice_ds.dataset_id, "bob", Permission.READ)  # downgrade, not duplicate
    shares = app.sharing.shares_for(people.alice, DS, alice_ds.dataset_id)
    assert [(s.grantee, s.permission) for s in shares] == [("bob", Permission.READ)]

    app.sharing.revoke(people.alice, DS, alice_ds.dataset_id, "bob")
    assert app.datasets.permission(people.bob, alice_ds.dataset_id) == Permission.NONE
    with pytest.raises(PermissionDeniedError):
        app.datasets.load(people.bob, alice_ds.dataset_id)
    with pytest.raises(NotFoundError):
        app.sharing.revoke(people.alice, DS, alice_ds.dataset_id, "bob")


def test_share_validation(app, people, alice_ds):
    for grantee in ("alice", "nobody"):
        with pytest.raises(ValidationError):
            app.sharing.share(people.alice, DS, alice_ds.dataset_id, grantee, Permission.READ)
    with pytest.raises(ValidationError):
        app.sharing.share(people.alice, DS, alice_ds.dataset_id, "bob", Permission.OWNER)
    app.auth.set_user_active(people.admin, "carol", False)
    with pytest.raises(ValidationError):
        app.sharing.share(people.alice, DS, alice_ds.dataset_id, "carol", Permission.READ)


def test_stranger_is_denied_and_the_denial_is_audited(app, people, alice_ds):
    with pytest.raises(PermissionDeniedError, match="not found, or you do not have access"):
        app.datasets.load(people.carol, alice_ds.dataset_id)
    # A missing id gives the same message, so ids cannot be probed
    with pytest.raises(PermissionDeniedError, match="not found, or you do not have access"):
        app.datasets.load(people.carol, "ds_doesnotexist")

    denied = app.logs.query(outcome="denied")
    assert len(denied) == 2
    assert denied.iloc[-1]["resource_id"] == alice_ds.dataset_id
    assert set(denied["username"]) == {"carol"}


def test_admin_has_owner_access(app, people, alice_ds):
    assert app.datasets.permission(people.admin, alice_ds.dataset_id) == Permission.OWNER
    app.sharing.share(people.admin, DS, alice_ds.dataset_id, "bob", Permission.READ)
    app.datasets.delete_dataset(people.admin, alice_ds.dataset_id)
    assert app.shares.for_grantee("bob") == []  # shares removed with the dataset


def test_deleting_a_user_removes_their_grants(app, people, alice_ds):
    app.sharing.share(people.alice, DS, alice_ds.dataset_id, "bob", Permission.READ)
    app.auth.delete_user(people.admin, "bob")
    assert app.sharing.shares_for(people.alice, DS, alice_ds.dataset_id) == []


# merging
def test_merge_creates_new_dataset_with_provenance(app, people, alice_ds):
    app.sharing.share(people.alice, DS, alice_ds.dataset_id, "bob", Permission.READ)
    bob_ds = app.datasets.create(people.bob, "bob data", pd.concat([_grasps(4), _grasps(4, offset=1)]))

    result = app.datasets.merge(people.bob, [alice_ds.dataset_id, bob_ds.dataset_id], "merged")

    assert result.rows_in == 16 and result.duplicates_dropped == 4 and result.rows_out == 12
    assert result.dataset.owner == "bob"
    assert set(result.dataset.parents) == {alice_ds.dataset_id, bob_ds.dataset_id}
    rows = app.datasets.load(people.bob, result.dataset.dataset_id)
    assert set(rows["source_dataset"]) == {alice_ds.dataset_id, bob_ds.dataset_id}
    # Alice's original is untouched, and she can see in her audit view that it was merged
    assert app.dataset_repo.find(alice_ds.dataset_id).row_count == 8
    alice_view = app.audit.query(people.alice, action="dataset_merged_from")
    assert list(alice_view["username"]) == ["bob"]


def test_merge_needs_read_on_every_source(app, people, alice_ds):
    bob_ds = app.datasets.create(people.bob, "bob data", _grasps(offset=1))
    with pytest.raises(PermissionDeniedError):
        app.datasets.merge(people.bob, [alice_ds.dataset_id, bob_ds.dataset_id], "merged")
    assert len(app.datasets.list_accessible(people.bob)) == 1  # nothing was created


def test_merge_into_target_needs_edit(app, people, alice_ds):
    bob_ds = app.datasets.create(people.bob, "bob data", _grasps(offset=1))
    app.sharing.share(people.alice, DS, alice_ds.dataset_id, "bob", Permission.READ)
    with pytest.raises(PermissionDeniedError):
        app.datasets.merge(people.bob, [bob_ds.dataset_id], target_id=alice_ds.dataset_id)

    app.sharing.share(people.alice, DS, alice_ds.dataset_id, "bob", Permission.EDIT)
    result = app.datasets.merge(people.bob, [bob_ds.dataset_id], target_id=alice_ds.dataset_id)
    assert result.dataset.dataset_id == alice_ds.dataset_id
    assert result.rows_out == 16 and bob_ds.dataset_id in result.dataset.parents


def test_merge_rejects_incompatible_schema_and_too_few_sources(app, people, alice_ds):
    bad = app.datasets.create(people.alice, "labels only", pd.DataFrame({"success": [0, 1]}))
    with pytest.raises(ValidationError, match="missing the columns"):
        app.datasets.merge(people.alice, [alice_ds.dataset_id, bad.dataset_id], "merged")
    with pytest.raises(ValidationError):
        app.datasets.merge(people.alice, [alice_ds.dataset_id], "merged")


def test_merge_rebalance_equalises_classes_per_pair(app, people):
    skewed = _grasps(10)
    skewed["success"] = [1] * 8 + [0] * 2
    a = app.datasets.create(people.alice, "skewed", skewed)
    b = app.datasets.create(people.alice, "other pair", _grasps(4, gripper="sdh", offset=3))
    result = app.datasets.merge(people.alice, [a.dataset_id, b.dataset_id], "balanced", rebalance=True)
    rows = app.datasets.load(people.alice, result.dataset.dataset_id)
    counts = rows.groupby(["gripper", "success"]).size()
    assert counts[("robotiq", 0)] == counts[("robotiq", 1)] == 2
    assert counts[("sdh", 0)] == counts[("sdh", 1)] == 2


# models
def test_model_sharing_levels(app, people):
    record = app.models.save(people.alice, *_trained())
    with pytest.raises(PermissionDeniedError):
        app.models.load(people.bob, record.record_id)

    app.sharing.share(people.alice, MODEL, record.record_id, "bob", Permission.READ)
    assert app.models.load(people.bob, record.record_id) is not None
    assert [r.record_id for r in app.models.records(people.bob)] == [record.record_id]
    with pytest.raises(PermissionDeniedError):
        app.models.rename(people.bob, record.record_id, "bob's name")

    app.sharing.share(people.alice, MODEL, record.record_id, "bob", Permission.EDIT)
    assert app.models.rename(people.bob, record.record_id, "Shared KNN").label == "Shared KNN"
    assert app.models.update_notes(people.bob, record.record_id, "works on cubes").notes == "works on cubes"
    with pytest.raises(PermissionDeniedError):
        app.models.delete(people.bob, record.record_id)

    app.models.delete(people.alice, record.record_id)
    assert app.models.records(people.bob) == []
    assert app.shares.for_grantee("bob") == []


# audit trail
def test_owner_sees_grantee_actions_but_stranger_does_not(app, people, alice_ds):
    app.sharing.share(people.alice, DS, alice_ds.dataset_id, "bob", Permission.READ)
    app.datasets.load(people.bob, alice_ds.dataset_id)
    with pytest.raises(PermissionDeniedError):
        app.datasets.append_rows(people.bob, alice_ds.dataset_id, _grasps(2, offset=9))

    alice_view = app.audit.query(people.alice)
    bob_actions = alice_view[alice_view["username"] == "bob"]
    assert {"dataset_read", "access_denied"} <= set(bob_actions["action"])

    carol_view = app.audit.query(people.carol)
    assert not (carol_view["resource_id"] == alice_ds.dataset_id).any()
    assert len(app.audit.query(people.admin)) >= len(alice_view)


def test_audit_filters_and_validation(app, people, alice_ds):
    app.sharing.share(people.alice, DS, alice_ds.dataset_id, "bob", Permission.READ)
    shares = app.audit.query(people.alice, action="share_granted")
    assert len(shares) == 1 and shares.iloc[0]["resource_type"] == "dataset"
    assert len(app.audit.query(people.alice, text="bob")) >= 1
    assert "share_granted" in app.audit.filter_options(people.alice)["action"]
    with pytest.raises(ValidationError):
        app.audit.query(people.alice, since="12/01/2026")
    with pytest.raises(ValidationError):
        app.audit.query(people.alice, since="2026-12-02", until="2026-12-01")


def test_old_log_files_without_resource_columns_still_load(app, people):
    path = app.db.table_path("activity_log")
    pd.DataFrame([{"timestamp": "2026-01-01 00:00:00 UTC", "username": "alice", "action": "login",
                   "details": "old"}]).to_csv(path, index=False)
    rows = app.audit.query(people.alice)
    assert rows.iloc[0]["outcome"] == "ok" and rows.iloc[0]["resource_id"] == ""


# migration
def test_migrate_legacy_is_idempotent(app, people, tmp_path):
    app.legacy_grasps.append(pd.concat([
        _grasps(4).assign(created_by="alice"),
        _grasps(2, offset=2).assign(created_by="bob"),
    ]))
    bundled = tmp_path / "bundled"
    bundled.mkdir()
    _grasps(6, offset=4).to_csv(bundled / "default.csv", index=False)
    pd.DataFrame({"not": [1]}).to_csv(bundled / "not_grasps.csv", index=False)

    created = app.datasets.migrate_legacy(app.legacy_grasps, bundled)
    assert sorted((d.owner, d.row_count) for d in created) == [("alice", 4), ("bob", 2), ("system", 6)]
    assert app.datasets.migrate_legacy(app.legacy_grasps, bundled) == []
    assert not app.legacy_grasps.path.exists()

    # Bundled data is readable by everyone but editable by no standard user
    system_id = next(d.dataset_id for d in created if d.owner == "system")
    assert app.datasets.permission(people.carol, system_id) == Permission.READ
    with pytest.raises(PermissionDeniedError):
        app.datasets.append_rows(people.carol, system_id, _grasps(2, offset=8))
