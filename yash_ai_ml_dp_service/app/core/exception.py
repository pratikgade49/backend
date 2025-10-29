"""Application-specific exception hierarchy."""

from __future__ import annotations

from typing import Any

from fastapi import status


class AppError(Exception):
    """Base class for domain-specific errors."""

    default_status = status.HTTP_500_INTERNAL_SERVER_ERROR
    default_code = "internal_error"

    def __init__(self, message: str, *, status_code: int | None = None, code: str | None = None, extra: Any = None):
        super().__init__(message)
        self.message = message
        self.status_code = status_code or self.default_status
        self.code = code or self.default_code
        self.extra = extra or {}

    def to_dict(self) -> dict[str, Any]:
        return {"error": self.code, "message": self.message, "details": self.extra}


class ValidationError(AppError):
    default_status = status.HTTP_400_BAD_REQUEST
    default_code = "validation_error"


class AuthenticationError(AppError):
    default_status = status.HTTP_401_UNAUTHORIZED
    default_code = "authentication_error"


class AuthorizationError(AppError):
    default_status = status.HTTP_403_FORBIDDEN
    default_code = "authorization_error"


class NotFoundError(AppError):
    default_status = status.HTTP_404_NOT_FOUND
    default_code = "not_found"


class RepositoryError(AppError):
    default_status = status.HTTP_500_INTERNAL_SERVER_ERROR
    default_code = "repository_error"


class UserNotFoundError(NotFoundError):
    pass


class InvalidCredentialsError(AuthenticationError):
    pass


class TokenExpiredError(AuthenticationError):
    default_code = "token_expired"


class TokenInvalidError(AuthenticationError):
    default_code = "token_invalid"


class PermissionDeniedError(AuthorizationError):
    pass
