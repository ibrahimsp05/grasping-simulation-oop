"""Application-level exception hierarchy for the Model layer."""

from __future__ import annotations


class AppError(Exception):
    """Base class for user-facing errors raised by Model services."""


class AuthError(AppError):
    """Raised on authentication failures (bad credentials, inactive account)."""


class PermissionDeniedError(AuthError):
    """Raised when a user lacks permission for an action."""


class ValidationError(AppError):
    """Raised when user-supplied input fails validation."""


class DatabaseError(AppError):
    """Raised when reading or writing persistent CSV storage fails."""


class NotFoundError(AppError):
    """Raised when a requested record (dataset, share, ...) does not exist."""


class InsufficientDataError(AppError):
    """Raised when a dataset has too few rows for an operation."""
