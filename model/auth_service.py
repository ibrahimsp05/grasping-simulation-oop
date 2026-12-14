"""Authentication, password hashing, and role-based access control."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets

from config import MIN_PASSWORD_LENGTH, MIN_USERNAME_LENGTH, RESERVED_USERNAMES, VALID_ROLES
from model.entities import User
from model.exceptions import AuthError, PermissionDeniedError, ValidationError
from model.persistence.database import ActivityLogRepository, ShareRepository, UserRepository, utc_now_iso

USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
PBKDF2_ITERATIONS = 120_000


def hash_password(password: str, salt: str | None = None) -> str:
    salt_hex = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt_hex),
        PBKDF2_ITERATIONS,
    ).hex()
    return f"{salt_hex}${digest}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt_hex, expected_digest = stored_hash.split("$", 1)
    except ValueError:
        return False
    candidate = hash_password(password, salt=salt_hex).split("$", 1)[1]
    return hmac.compare_digest(candidate, expected_digest)


class AuthService:
    """Manages user registration, login, admin bootstrap, and user administration."""

    def __init__(
        self,
        users: UserRepository,
        logs: ActivityLogRepository,
        shares: ShareRepository | None = None,
    ) -> None:
        self._users = users
        self._logs = logs
        self._shares = shares

    # validation
    @staticmethod
    def _validate_username(username: str) -> str:
        clean = (username or "").strip()
        if len(clean) < MIN_USERNAME_LENGTH:
            raise ValidationError(f"Username must be at least {MIN_USERNAME_LENGTH} characters.")
        if not USERNAME_RE.match(clean):
            raise ValidationError("Username may only contain letters, digits, '.', '_', or '-'.")
        if clean.lower() in RESERVED_USERNAMES:
            raise ValidationError(f"'{clean}' is reserved by the system; choose another username.")
        return clean

    @staticmethod
    def _validate_password(password: str) -> str:
        if not password or len(password) < MIN_PASSWORD_LENGTH:
            raise ValidationError(f"Password must be at least {MIN_PASSWORD_LENGTH} characters.")
        return password

    @staticmethod
    def require_admin(actor: User | None) -> None:
        if actor is None or not actor.is_admin:
            raise PermissionDeniedError("Administrator privileges are required for this action.")

    # bootstrap & auth
    def needs_admin_setup(self) -> bool:
        return not self._users.has_any_admin()

    def setup_admin(self, username: str, password: str) -> User:
        if not self.needs_admin_setup():
            raise AuthError("An administrator account already exists.")
        clean_user = self._validate_username(username)
        self._validate_password(password)
        if self._users.find_by_username(clean_user) is not None:
            raise ValidationError(f"Username '{clean_user}' is already taken.")
        admin = User(
            username=clean_user,
            role="admin",
            password_hash=hash_password(password),
            created_at=utc_now_iso(),
            active=True,
        )
        self._users.add(admin)
        self._logs.log(clean_user, "admin_setup", "Created initial administrator account.")
        return admin

    def register_user(
        self,
        username: str,
        password: str,
        role: str = "user",
        actor: User | None = None,
    ) -> User:
        clean_user = self._validate_username(username)
        self._validate_password(password)
        if role not in VALID_ROLES:
            raise ValidationError(f"Invalid role '{role}'. Choose from {VALID_ROLES}.")
        if role == "admin":
            self.require_admin(actor)
        if self._users.find_by_username(clean_user) is not None:
            raise ValidationError(f"Username '{clean_user}' is already taken.")

        user = User(
            username=clean_user,
            role=role,
            password_hash=hash_password(password),
            created_at=utc_now_iso(),
            active=True,
        )
        self._users.add(user)
        by_who = actor.username if actor else clean_user
        self._logs.log(by_who, "register_user", f"Created account '{clean_user}' (role={role}).")
        return user

    def login(self, username: str, password: str) -> User:
        clean_user = (username or "").strip()
        if not clean_user or not password:
            raise AuthError("Please enter both username and password.")
        user = self._users.find_by_username(clean_user)
        if user is None or not verify_password(password, user.password_hash):
            self._logs.log(clean_user or "anonymous", "login_failed", "Invalid credentials.")
            raise AuthError("Invalid username or password.")
        if not user.active:
            self._logs.log(user.username, "login_blocked", "Account is deactivated.")
            raise AuthError("This account has been deactivated. Contact an administrator.")
        self._logs.log(user.username, "login", f"Logged in (role={user.role}).")
        return user

    def logout(self, user: User | None) -> None:
        if user is not None:
            self._logs.log(user.username, "logout", "Logged out.")

    def list_share_targets(self, actor: User | None) -> list[str]:
        """Usernames of other active accounts, for picking who to share with (no hashes exposed)."""
        if actor is None:
            raise PermissionDeniedError("Please sign in first.")
        return sorted(
            (u.username for u in self._users.list_all() if u.active and u.username.lower() != actor.username.lower()),
            key=str.lower,
        )

    # admin user management
    def list_users(self, actor: User) -> list[User]:
        self.require_admin(actor)
        return self._users.list_all()

    def set_user_role(self, actor: User, target_username: str, new_role: str) -> User:
        self.require_admin(actor)
        if new_role not in VALID_ROLES:
            raise ValidationError(f"Invalid role '{new_role}'.")
        target = self._users.find_by_username(target_username)
        if target is None:
            raise ValidationError(f"User '{target_username}' not found.")
        if target.username.lower() == actor.username.lower() and new_role != "admin":
            raise ValidationError("You cannot demote your own account.")
        if target.is_admin and new_role != "admin" and self._users.count_active_admins() <= 1:
            raise ValidationError("Cannot demote the last active administrator.")
        updated = User(
            username=target.username,
            role=new_role,
            password_hash=target.password_hash,
            created_at=target.created_at,
            active=target.active,
        )
        self._users.update(updated)
        self._logs.log(actor.username, "change_role", f"Set '{target.username}' role to '{new_role}'.")
        return updated

    def set_user_active(self, actor: User, target_username: str, active: bool) -> User:
        self.require_admin(actor)
        target = self._users.find_by_username(target_username)
        if target is None:
            raise ValidationError(f"User '{target_username}' not found.")
        if not active and target.username.lower() == actor.username.lower():
            raise ValidationError("You cannot deactivate your own account.")
        if not active and target.is_admin and self._users.count_active_admins() <= 1:
            raise ValidationError("Cannot deactivate the last active administrator.")
        updated = User(
            username=target.username,
            role=target.role,
            password_hash=target.password_hash,
            created_at=target.created_at,
            active=active,
        )
        self._users.update(updated)
        state = "activated" if active else "deactivated"
        self._logs.log(actor.username, "change_status", f"{state.capitalize()} '{target.username}'.")
        return updated

    def delete_user(self, actor: User, target_username: str) -> None:
        self.require_admin(actor)
        target = self._users.find_by_username(target_username)
        if target is None:
            raise ValidationError(f"User '{target_username}' not found.")
        if target.username.lower() == actor.username.lower():
            raise ValidationError("You cannot delete your own account.")
        if target.is_admin and self._users.count_active_admins() <= 1:
            raise ValidationError("Cannot delete the last active administrator.")
        self._users.delete(target.username)
        revoked = self._shares.delete_for_user(target.username) if self._shares is not None else 0
        self._logs.log(actor.username, "delete_user", f"Deleted user '{target.username}' ({revoked} shares removed).")
