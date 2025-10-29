"""Security helpers for authentication and authorization."""

import base64
import hashlib
import hmac
import logging
import secrets
from datetime import datetime, timedelta
from typing import Any, Union, Dict

from jose import JWTError, jwt

from app.core.config import get_settings

logger = logging.getLogger(__name__)

_ALGORITHM_NAME = "pbkdf2_sha256"
_HASH_NAME = "sha256"
_ITERATIONS = 390_000
_SALT_BYTES = 16
_DERIVED_KEY_BYTES = 32
_MAX_PASSWORD_BYTES = 4096


def _hash_password(password: str, salt: bytes, iterations: int) -> bytes:
    encoded = password.encode("utf-8")
    if len(encoded) > _MAX_PASSWORD_BYTES:
        msg = f"Password exceeds {_MAX_PASSWORD_BYTES} bytes after UTF-8 encoding"
        raise ValueError(msg)

    return hashlib.pbkdf2_hmac(
        _HASH_NAME,
        encoded,
        salt,
        iterations,
        dklen=_DERIVED_KEY_BYTES,
    )


def _encode_segment(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _decode_segment(encoded: str) -> bytes:
    padding = "=" * (-len(encoded) % 4)
    return base64.urlsafe_b64decode(encoded + padding)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Check whether a plain password matches a hashed password."""
    try:
        algorithm, iteration_str, salt_segment, hash_segment = hashed_password.split("$", 3)
    except ValueError:
        logger.warning("Stored password hash missing expected segments; rejecting login attempt")
        return False

    if algorithm != _ALGORITHM_NAME:
        logger.warning("Unsupported password hash algorithm '%s'", algorithm)
        return False

    try:
        iterations = int(iteration_str)
        salt = _decode_segment(salt_segment)
        expected_hash = _decode_segment(hash_segment)
    except (ValueError, base64.binascii.Error):
        logger.warning("Stored password hash has invalid encoding; rejecting login attempt")
        return False

    derived = _hash_password(plain_password, salt, iterations)
    return hmac.compare_digest(derived, expected_hash)


def get_password_hash(password: str) -> str:
    """Hash a password for storage."""
    salt = secrets.token_bytes(_SALT_BYTES)
    derived = _hash_password(password, salt, _ITERATIONS)
    return "$".join(
        (
            _ALGORITHM_NAME,
            str(_ITERATIONS),
            _encode_segment(salt),
            _encode_segment(derived),
        )
    )


def create_access_token(subject: str, expires_delta: Union[timedelta, None] = None) -> str:
    """Create a signed JWT access token."""
    settings = get_settings()
    expire = datetime.utcnow() + (expires_delta or timedelta(minutes=settings.access_token_expire_minutes))
    to_encode: Dict[str, Any] = {"sub": subject, "exp": expire}
    encoded_jwt = jwt.encode(to_encode, settings.secret_key, algorithm=settings.algorithm)
    return encoded_jwt


def decode_access_token(token: str) -> Union[Dict[str, Any], None]:
    """Decode a JWT token and return the payload if valid."""
    settings = get_settings()
    try:
        payload = jwt.decode(token, settings.secret_key, algorithms=[settings.algorithm])
    except JWTError:
        return None
    return payload


# Add get_current_user function for import
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session
from app.core.database import get_db
from app.model.db_models import User

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")

async def get_current_user(db: Session = Depends(get_db), token: str = Depends(oauth2_scheme)) -> User:
    payload = decode_access_token(token)
    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )
    user = db.query(User).filter(User.username == payload['sub']).first()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found",
        )
    return user

def require_admin(current_user: User):
    if not current_user.is_admin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin access required"
        )
