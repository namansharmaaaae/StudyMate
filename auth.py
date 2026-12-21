"""Accounts and sessions for StudyMate (Python standard library only).

Users and sessions live in a small SQLite database under the data
directory (STUDY_MATE_DATA_DIR, default ./studymate_data). Passwords are
stored as salted PBKDF2-HMAC-SHA256 hashes; session cookies carry a
random token whose SHA-256 hash is what the database keeps, so a leaked
database does not leak usable sessions.

Google sign-in uses the OAuth 2.0 authorization-code flow and is enabled
only when GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET are set in the
environment. Email + password accounts work either way.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

SESSION_COOKIE = "studymate_session"
SESSION_TTL_SECONDS = 30 * 24 * 3600  # 30 days
_PBKDF2_ITERATIONS = 200_000
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_USERINFO_URL = "https://openidconnect.googleapis.com/v1/userinfo"


class AuthError(Exception):
    """User-facing auth failure with an HTTP status."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def _hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode(), salt, _PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"


def _check_password(password: str, stored: str | None) -> bool:
    if not stored:
        return False
    try:
        _, iterations, salt_hex, digest_hex = stored.split("$")
        digest = hashlib.pbkdf2_hmac(
            "sha256", password.encode(), bytes.fromhex(salt_hex),
            int(iterations))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(digest.hex(), digest_hex)


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def validate_credentials(email: str, password: str, name: str = "") -> tuple[str, str]:
    email = (email or "").strip().lower()
    name = (name or "").strip()
    if not _EMAIL_RE.match(email) or len(email) > 254:
        raise AuthError("Enter a valid email address.")
    if len(password or "") < 8:
        raise AuthError("Password must be at least 8 characters.")
    if len(password) > 256:
        raise AuthError("Password is too long.")
    if len(name) > 80:
        raise AuthError("Name is too long.")
    return email, name


class AuthDB:
    """SQLite-backed users + sessions. One connection, lock-guarded."""

    def __init__(self, data_dir: str | Path):
        self.dir = Path(data_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "auth.db"
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock, self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    name TEXT NOT NULL DEFAULT '',
                    password_hash TEXT,
                    google_sub TEXT UNIQUE,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    token_hash TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL REFERENCES users(id),
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL
                );
                """)

    # -- users ---------------------------------------------------------------
    @staticmethod
    def _public(row: sqlite3.Row) -> dict:
        return {"id": row["id"], "email": row["email"],
                "name": row["name"] or row["email"].split("@")[0]}

    def register(self, email: str, password: str, name: str = "") -> dict:
        email, name = validate_credentials(email, password, name)
        with self._lock:
            existing = self._conn.execute(
                "SELECT id FROM users WHERE email = ?", (email,)).fetchone()
            if existing:
                raise AuthError(
                    "An account with this email already exists. Log in instead.",
                    409)
            with self._conn:
                cursor = self._conn.execute(
                    "INSERT INTO users (email, name, password_hash, created_at)"
                    " VALUES (?, ?, ?, ?)",
                    (email, name, _hash_password(password), time.time()))
            row = self._conn.execute(
                "SELECT * FROM users WHERE id = ?",
                (cursor.lastrowid,)).fetchone()
        return self._public(row)

    def authenticate(self, email: str, password: str) -> dict:
        email = (email or "").strip().lower()
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM users WHERE email = ?", (email,)).fetchone()
        # Generic error either way: never reveal whether the email exists.
        if row is None or not _check_password(password or "",
                                              row["password_hash"]):
            raise AuthError("Invalid email or password.", 401)
        return self._public(row)

    def upsert_google_user(self, google_sub: str, email: str,
                           name: str = "") -> dict:
        email = (email or "").strip().lower()
        if not google_sub or not _EMAIL_RE.match(email):
            raise AuthError("Google did not return a usable account.", 400)
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM users WHERE google_sub = ?",
                (google_sub,)).fetchone()
            if row is None:
                row = self._conn.execute(
                    "SELECT * FROM users WHERE email = ?",
                    (email,)).fetchone()
            if row is None:
                with self._conn:
                    cursor = self._conn.execute(
                        "INSERT INTO users (email, name, google_sub, created_at)"
                        " VALUES (?, ?, ?, ?)",
                        (email, (name or "").strip()[:80], google_sub,
                         time.time()))
                user_id = cursor.lastrowid
            else:
                user_id = row["id"]
                with self._conn:
                    # Link the Google identity to the existing account.
                    self._conn.execute(
                        "UPDATE users SET google_sub = ?,"
                        " name = CASE WHEN name = '' THEN ? ELSE name END"
                        " WHERE id = ?",
                        (google_sub, (name or "").strip()[:80], user_id))
            row = self._conn.execute(
                "SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return self._public(row)

    # -- sessions --------------------------------------------------------------
    def create_session(self, user_id: int) -> str:
        token = secrets.token_urlsafe(32)
        now = time.time()
        with self._lock, self._conn:
            self._conn.execute(
                "DELETE FROM sessions WHERE expires_at < ?", (now,))
            self._conn.execute(
                "INSERT INTO sessions (token_hash, user_id, created_at,"
                " expires_at) VALUES (?, ?, ?, ?)",
                (_token_hash(token), user_id, now, now + SESSION_TTL_SECONDS))
        return token

    def user_for_token(self, token: str | None) -> dict | None:
        if not token:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT u.* FROM sessions s JOIN users u ON u.id = s.user_id"
                " WHERE s.token_hash = ? AND s.expires_at > ?",
                (_token_hash(token), time.time())).fetchone()
        return self._public(row) if row else None

    def delete_session(self, token: str | None) -> None:
        if not token:
            return
        with self._lock, self._conn:
            self._conn.execute(
                "DELETE FROM sessions WHERE token_hash = ?",
                (_token_hash(token),))


# -- Google OAuth ---------------------------------------------------------------

def google_enabled() -> bool:
    return bool(os.environ.get("GOOGLE_CLIENT_ID")
                and os.environ.get("GOOGLE_CLIENT_SECRET"))


def google_auth_url(redirect_uri: str, state: str) -> str:
    params = {
        "client_id": os.environ["GOOGLE_CLIENT_ID"],
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": "openid email profile",
        "state": state,
        "prompt": "select_account",
    }
    return GOOGLE_AUTH_URL + "?" + urllib.parse.urlencode(params)


def google_exchange_code(code: str, redirect_uri: str) -> dict:
    """Swap the authorization code for tokens, then fetch the profile."""
    body = urllib.parse.urlencode({
        "code": code,
        "client_id": os.environ["GOOGLE_CLIENT_ID"],
        "client_secret": os.environ["GOOGLE_CLIENT_SECRET"],
        "redirect_uri": redirect_uri,
        "grant_type": "authorization_code",
    }).encode()
    request = urllib.request.Request(
        GOOGLE_TOKEN_URL, data=body,
        headers={"Content-Type": "application/x-www-form-urlencoded"})
    with urllib.request.urlopen(request, timeout=20) as response:
        tokens = json.loads(response.read())
    access_token = tokens.get("access_token")
    if not access_token:
        raise AuthError("Google sign-in failed. Try again.", 400)
    request = urllib.request.Request(
        GOOGLE_USERINFO_URL,
        headers={"Authorization": f"Bearer {access_token}"})
    with urllib.request.urlopen(request, timeout=20) as response:
        profile = json.loads(response.read())
    if not profile.get("email_verified", True):
        raise AuthError("That Google email is not verified.", 400)
    return profile
