"""Unit tests for pandas CSV persistence, AuthService, GraspService, and ReportService."""

from __future__ import annotations

import pandas as pd
import pytest

from model.auth_service import AuthService
from model.exceptions import AuthError, PermissionDeniedError, ValidationError
from model.grasp_service import GraspService
from model.ml import FileModelStore
from model.persistence import (
    ActivityLogRepository,
    CsvDatabase,
    GraspRepository,
    ReportRepository,
    UserRepository,
)
from model.report_service import ReportService


@pytest.fixture
def services(tmp_path):
    db = CsvDatabase(tmp_path)
    users = UserRepository(db)
    grasps_repo = GraspRepository(db)
    logs = ActivityLogRepository(db)
    reports_repo = ReportRepository(db)
    auth = AuthService(users, logs)
    grasps = GraspService(grasps_repo, logs, default_dataset_path=tmp_path / "missing_default.csv")
    store = FileModelStore(tmp_path / "models")
    reports = ReportService(grasps, logs, users, reports_repo, store)
    return auth, grasps, reports, logs


def test_admin_setup_login_and_rbac(services):
    auth, _, _, _ = services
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


def test_grasp_ownership_filtering_and_deletion(services, tmp_path):
    auth, grasps, _, _ = services
    admin = auth.setup_admin("admin", "secret123")
    alice = auth.register_user("alice", "pass1234", role="user")
    bob = auth.register_user("bob", "pass1234", role="user")

    grasps.append_simulation_results(
        pd.DataFrame([
            {"gripper": "robotiq", "object": "cube", "success": 1},
            {"gripper": "robotiq", "object": "cylinder", "success": 0},
        ]),
        alice.username,
    )
    grasps.append_simulation_results(
        pd.DataFrame([{"gripper": "sdh", "object": "cube", "success": 1}]),
        bob.username,
    )

    alice_rows = grasps.load_dataset(grasps.user_grasps_path, actor=alice)
    bob_rows = grasps.load_dataset(grasps.user_grasps_path, actor=bob)
    admin_rows = grasps.load_dataset(grasps.user_grasps_path, actor=admin)

    assert len(alice_rows) == 2 and set(alice_rows["created_by"]) == {"alice"}
    assert len(bob_rows) == 1 and set(bob_rows["created_by"]) == {"bob"}
    assert len(admin_rows) == 3

    filtered = grasps.filter_grasps(alice_rows, gripper="robotiq", outcome="Success")
    assert len(filtered) == 1

    # Alice deletes only her own grasps; Bob's remain intact
    assert grasps.delete_own_grasps(alice) == 2
    assert len(grasps.load_dataset(grasps.user_grasps_path, actor=alice)) == 0
    assert len(grasps.load_dataset(grasps.user_grasps_path, actor=bob)) == 1

    out_csv = tmp_path / "exported.csv"
    grasps.export_csv(filtered, out_csv, alice.username)
    assert len(pd.read_csv(out_csv)) == 1


def test_report_persistence_ownership_and_export(services, tmp_path):
    auth, grasps, reports, _ = services
    admin = auth.setup_admin("admin", "secret123")
    alice = auth.register_user("alice", "pass1234", role="user")
    bob = auth.register_user("bob", "pass1234", role="user")

    grasps.append_simulation_results(
        pd.DataFrame([{"gripper": "robotiq", "object": "cube", "success": 1}]),
        alice.username,
    )

    rep_a = reports.generate_and_save_report(alice)
    rep_b = reports.generate_and_save_report(bob)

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
