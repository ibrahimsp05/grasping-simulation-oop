"""Shared fixtures: the whole Model layer wired against a temporary storage folder."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from model.app_services import AppServices, build_services


@pytest.fixture
def app(tmp_path) -> AppServices:
    return build_services(tmp_path)


@pytest.fixture
def people(app) -> SimpleNamespace:
    """An admin and three standard users: alice (owner), bob (grantee), carol (stranger)."""
    return SimpleNamespace(
        admin=app.auth.setup_admin("admin", "secret123"),
        alice=app.auth.register_user("alice", "pass1234"),
        bob=app.auth.register_user("bob", "pass1234"),
        carol=app.auth.register_user("carol", "pass1234"),
    )
