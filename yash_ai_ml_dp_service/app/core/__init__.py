"""Core application utilities such as configuration and security."""

from .config import Settings, get_settings, settings_as_dict
from .database import setup_tables, get_db, init_db
from app.model.db import SessionLocal
from .security import create_access_token, decode_access_token, get_password_hash, verify_password
from .lifespan import application_lifespan
from .exception import (
    UserNotFoundError, InvalidCredentialsError, TokenExpiredError, TokenInvalidError, PermissionDeniedError,
)

__all__ = [
    "Settings",
    "get_settings",
    "settings_as_dict",
    "setup_tables",
    "SessionLocal",
    "get_db",
    "init_db",
    "create_access_token",
    "decode_access_token",
    "get_password_hash",
    "verify_password",
    "application_lifespan",
    "UserNotFoundError",
    "InvalidCredentialsError",
    "TokenExpiredError",
    "TokenInvalidError",
    "PermissionDeniedError",
]
