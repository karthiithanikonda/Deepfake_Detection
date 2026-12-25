"""Accounts: Argon2 password hashing and signed, expiring access tokens."""
from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from datetime import timedelta

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError
from fastapi import Depends, HTTPException
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from backend.database.models import User, get_session, now
from backend.core.settings import get_settings

_hasher = PasswordHasher()
_DUMMY_HASH = _hasher.hash("no-such-user")
_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/token")
ALGORITHM = "HS256"


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(user: User | None, password: str) -> bool:
    """Take the same time for unknown users, so login does not reveal who has an account."""
    try:
        return _hasher.verify(user.password_hash if user else _DUMMY_HASH, password) and user is not None
    except (VerificationError, InvalidHashError):
        return False


def create_token(user: User) -> tuple[str, int]:
    seconds = get_settings().access_token_expire_minutes * 60
    payload = {"sub": user.user_id, "exp": now() + timedelta(seconds=seconds)}
    return jwt.encode(payload, get_settings().secret_key, algorithm=ALGORITHM), seconds


def current_user(token: str = Depends(_scheme), session: Session = Depends(get_session)) -> User:
    error = HTTPException(401, "Please log in again.", headers={"WWW-Authenticate": "Bearer"})
    try:
        payload = jwt.decode(token, get_settings().secret_key, algorithms=[ALGORITHM],
                             options={"require": ["sub", "exp"]})
    except jwt.PyJWTError as exc:
        raise error from exc
    user = session.get(User, payload["sub"])
    if user is None:
        raise error
    return user


class AttemptLimiter:
    """Slows password guessing: at most `limit` failed logins per name and address in a window."""

    def __init__(self, limit: int = 8, window: float = 300.0):
        self.limit, self.window = limit, window
        self._failures: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def _recent(self, key: str) -> deque[float]:
        entries = self._failures[key]
        while entries and time.monotonic() - entries[0] > self.window:
            entries.popleft()
        return entries

    def check(self, key: str) -> None:
        with self._lock:
            if len(self._recent(key)) >= self.limit:
                raise HTTPException(429, "Too many failed logins. Wait five minutes and try again.")

    def fail(self, key: str) -> None:
        with self._lock:
            self._recent(key).append(time.monotonic())

    def reset(self, key: str) -> None:
        with self._lock:
            self._failures.pop(key, None)


login_limiter = AttemptLimiter()
