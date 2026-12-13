"""Unit tests for pandas CSV persistence, AuthService, GraspService, and ReportService."""

from __future__ import annotations

import pandas as pd
import pytest

from model.exceptions import AuthError, PermissionDeniedError, ValidationError


def test_admin_setup_login_and_rbac(app):
    auth = app.auth
    assert auth.needs_admin_setup() is True

    admin = auth.setup_admin("admin", "secret123")
    assert admin.is_admin
    assert auth.needs_admin_setup() is False

    logged = auth.login("admin", "secret123")
    assert logged.username == "admin"

    with pytest.raises(AuthError):
        auth.login("admin", "wrongpass")

    user = auth.register_user("alice", "pass1234", role="user")
    assert not user.is_admin

    with pytest.raises(PermissionDeniedError):
        auth.list_users(user)

    assert len(auth.list_users(admin)) == 2

    with pytest.raises(ValidationError):
        auth.set_user_role(admin, "admin", "user")
    with pytest.raises(ValidationError):
        auth.delete_user(admin, "admin")

    auth.set_user_active(admin, "alice", False)
    with pytest.raises(AuthError):
        auth.login("alice", "pass1234")
    auth.delete_user(admin, "alice")
    assert len(auth.list_users(admin)) == 1


def test_reserved_usernames_cannot_be_registered(app):
    with pytest.raises(ValidationError):
        app.auth.register_user("System", "pass1234")


def test_grasp_ownership_filtering_and_deletion(app, people, tmp_path):
    alice, bob, admin = people.alice, people.bob, people.admin
    a_ds = app.grasps.save_simulation_results(
        pd.DataFrame([
            {"gripper": "robotiq", "object": "cube", "success": 1},
            {"gripper": "robotiq", "object": "cylinder", "success": 0},
        ]),
        alice,
        new_name="alice run",
    )
    b_ds = app.grasps.save_simulation_results(
        pd.DataFrame([{"gripper": "sdh", "object": "cube", "success": 1}]),
        bob,
        new_name="bob run",
    )

    alice_rows = app.datasets.load(alice, a_ds.dataset_id)
    assert len(alice_rows) == 2 and set(alice_rows["created_by"]) == {"alice"}
    assert [d.dataset_id for d, _ in app.datasets.list_accessible(alice)] == [a_ds.dataset_id]
    assert len(app.datasets.list_accessible(admin)) == 2

    # Ownership: Bob cannot read Alice's dataset without a share
    with pytest.raises(PermissionDeniedError):
        app.datasets.load(bob, a_ds.dataset_id)

    filtered = app.grasps.filter_grasps(alice_rows, gripper="robotiq", outcome="Success")
    assert len(filtered) == 1

    # Appending to your own dataset keeps one dataset, not two
    app.grasps.save_simulation_results(
        pd.DataFrame([{"gripper": "robotiq", "object": "cube", "success": 0}]), alice, dataset_id=a_ds.dataset_id
    )
    assert app.dataset_repo.find(a_ds.dataset_id).row_count == 3

    # Alice deletes only her own dataset; Bob's remains intact
    app.datasets.delete_dataset(alice, a_ds.dataset_id)
    assert app.datasets.list_accessible(alice) == []
    assert len(app.datasets.load(bob, b_ds.dataset_id)) == 1

    out_csv = tmp_path / "exported.csv"
    app.grasps.export_csv(filtered, out_csv, alice)
    assert len(pd.read_csv(out_csv)) == 1


def test_report_persistence_ownership_and_export(app, people, tmp_path):
    admin, alice, bob = people.admin, people.alice, people.bob
    reports = app.reports

    app.grasps.save_simulation_results(
        pd.DataFrame([{"gripper": "robotiq", "object": "cube", "success": 1}]), alice, new_name="a"
    )

    rep_a = reports.generate_and_save_report(alice)
    rep_b = reports.generate_and_save_report(bob)
    assert "Total rows:   1" in rep_a["content"]

    assert len(reports.list_reports(alice)) == 1
    assert len(reports.list_reports(bob)) == 1
    assert len(reports.list_reports(admin)) == 2

    # Bob cannot delete Alice's report
    with pytest.raises(PermissionDeniedError):
        reports.delete_report(bob, rep_a["report_id"])

    # Alice can delete her own report
    reports.delete_report(alice, rep_a["report_id"])
    assert len(reports.list_reports(alice)) == 0

    dest = tmp_path / "report.txt"
    reports.export_report(rep_b["content"], dest, bob)
    assert dest.exists() and "Robotic Grasp Planner" in dest.read_text(encoding="utf-8")
