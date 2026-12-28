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

import db as dbmod
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

SESSION_COOKIE = "studymate_session"
SESSION_TTL_SECONDS = 30 * 24 * 3600  # 30 days
_PBKDF2_ITERATIONS = 200_000
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
# Strong password: 8-20 chars with lowercase, UPPERCASE, a number and a
# special character. Applied when a password is SET (register/reset),
# never at login, so existing passwords keep working.
PASSWORD_RE = re.compile(
    r"^(?=.*[a-z])(?=.*[A-Z])(?=.*\d)(?=.*[^A-Za-z0-9]).{8,20}$")
PASSWORD_RULE = ("Password must be 8 to 20 characters and include "
                 "an uppercase letter, a lowercase letter, a number "
                 "and a special character (like @, # or !).")


def validate_password(password: str) -> None:
    if len(password or "") > 20:
        raise AuthError("Password must be at most 20 characters.")
    if not PASSWORD_RE.match(password or ""):
        raise AuthError(PASSWORD_RULE)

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
    validate_password(password)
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
        self.db = dbmod.DB(self.path)
        if self.db.pg:
            self.db.script([
                "CREATE TABLE IF NOT EXISTS users (id SERIAL PRIMARY KEY,"
                " email TEXT NOT NULL UNIQUE, name TEXT NOT NULL DEFAULT '',"
                " password_hash TEXT, google_sub TEXT UNIQUE,"
                " created_at DOUBLE PRECISION NOT NULL)",
                "CREATE TABLE IF NOT EXISTS sessions (token_hash TEXT PRIMARY KEY,"
                " user_id INTEGER NOT NULL, created_at DOUBLE PRECISION NOT NULL,"
                " expires_at DOUBLE PRECISION NOT NULL)",
                "ALTER TABLE users ADD COLUMN IF NOT EXISTS github_id TEXT UNIQUE",
                "ALTER TABLE users ADD COLUMN IF NOT EXISTS college TEXT NOT NULL DEFAULT ''",
                "ALTER TABLE users ADD COLUMN IF NOT EXISTS course TEXT NOT NULL DEFAULT ''",
                "ALTER TABLE users ADD COLUMN IF NOT EXISTS year TEXT NOT NULL DEFAULT ''",
                "ALTER TABLE users ADD COLUMN IF NOT EXISTS profile_done INTEGER NOT NULL DEFAULT 0",
                "ALTER TABLE users ADD COLUMN IF NOT EXISTS blocked INTEGER NOT NULL DEFAULT 0"])
        else:
            self.db.script([
                "CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY"
                " AUTOINCREMENT, email TEXT NOT NULL UNIQUE COLLATE NOCASE,"
                " name TEXT NOT NULL DEFAULT '', password_hash TEXT,"
                " google_sub TEXT UNIQUE, created_at REAL NOT NULL)",
                "CREATE TABLE IF NOT EXISTS sessions (token_hash TEXT PRIMARY KEY,"
                " user_id INTEGER NOT NULL REFERENCES users(id),"
                " created_at REAL NOT NULL, expires_at REAL NOT NULL)"])
            for column in (
                    "github_id TEXT UNIQUE",
                    "college TEXT NOT NULL DEFAULT ''",
                    "course TEXT NOT NULL DEFAULT ''",
                    "year TEXT NOT NULL DEFAULT ''",
                    "profile_done INTEGER NOT NULL DEFAULT 0",
                    "blocked INTEGER NOT NULL DEFAULT 0"):
                try:
                    self.db.execute(
                        f"ALTER TABLE users ADD COLUMN {column}")
                except Exception:
                    pass  # column already exists

    # -- users ---------------------------------------------------------------
    @staticmethod
    def _public(row: dict) -> dict:
        return {"id": row["id"], "email": row["email"],
                "name": row["name"] or row["email"].split("@")[0],
                "college": row.get("college") or "",
                "course": row.get("course") or "",
                "year": row.get("year") or "",
                "profile_done": bool(row.get("profile_done")),
                "blocked": bool(row.get("blocked")),
                "created_at": row.get("created_at")}

    @staticmethod
    def _check_blocked(row: dict | None) -> None:
        if row is not None and row.get("blocked"):
            raise AuthError(
                "This account has been blocked. "
                "Please contact the admin.", 403)

    def update_profile(self, user_id: int, name: str, college: str,
                       course: str, year: str) -> dict:
        name = (name or "").strip()[:80]
        college = (college or "").strip()[:120]
        course = (course or "").strip()[:80]
        year = (year or "").strip()[:20]
        if not name:
            raise AuthError("Enter your name.")
        if not college:
            raise AuthError("Enter your college or school.")
        if not course:
            raise AuthError("Enter your course, like B.Tech CSE.")
        if year not in ("1", "2", "3", "4", "PG", "Other"):
            raise AuthError("Pick your year.")
        with self._lock:
            self.db.execute(
                "UPDATE users SET name = ?, college = ?, course = ?,"
                " year = ?, profile_done = 1 WHERE id = ?",
                (name, college, course, year, user_id))
            row = (self.db.execute(
                "SELECT * FROM users WHERE id = ?", (user_id,))
                or [None])[0]
        if row is None:
            raise AuthError("Account not found.", 404)
        return self._public(row)

    def register(self, email: str, password: str, name: str = "") -> dict:
        email, name = validate_credentials(email, password, name)
        with self._lock:
            existing = (self.db.execute("SELECT id FROM users WHERE email = ?", (email,)) or [None])[0]
            if existing:
                raise AuthError(
                    "An account with this email already exists. Log in instead.",
                    409)
            new_id = self.db.insert_id(
                "INSERT INTO users (email, name, password_hash, created_at)"
                " VALUES (?, ?, ?, ?)",
                (email, name, _hash_password(password), time.time()))
            row = (self.db.execute("SELECT * FROM users WHERE id = ?", (new_id,)) or [None])[0]
        return self._public(row)

    def authenticate(self, email: str, password: str) -> dict:
        email = (email or "").strip().lower()
        with self._lock:
            row = (self.db.execute("SELECT * FROM users WHERE email = ?", (email,)) or [None])[0]
        # Generic error either way: never reveal whether the email exists.
        if row is None or not _check_password(password or "",
                                              row["password_hash"]):
            raise AuthError("Invalid email or password.", 401)
        self._check_blocked(row)
        return self._public(row)

    def upsert_google_user(self, google_sub: str, email: str,
                           name: str = "") -> dict:
        email = (email or "").strip().lower()
        if not google_sub or not _EMAIL_RE.match(email):
            raise AuthError("Google did not return a usable account.", 400)
        with self._lock:
            row = (self.db.execute("SELECT * FROM users WHERE google_sub = ?", (google_sub,)) or [None])[0]
            if row is None:
                row = (self.db.execute("SELECT * FROM users WHERE email = ?", (email,)) or [None])[0]
            if row is None:
                user_id = self.db.insert_id(
                    "INSERT INTO users (email, name, google_sub, created_at)"
                    " VALUES (?, ?, ?, ?)",
                    (email, (name or "").strip()[:80], google_sub,
                     time.time()))
            else:
                user_id = row["id"]
                if True:
                    self.db.execute(
                        "UPDATE users SET google_sub = ?,"
                        " name = CASE WHEN name = '' THEN ? ELSE name END"
                        " WHERE id = ?",
                        (google_sub, (name or "").strip()[:80], user_id))
            row = (self.db.execute("SELECT * FROM users WHERE id = ?", (user_id,)) or [None])[0]
        self._check_blocked(row)
        return self._public(row)

    def upsert_github_user(self, github_id: str, email: str,
                           name: str = "") -> dict:
        email = (email or "").strip().lower()
        if not github_id or not _EMAIL_RE.match(email):
            raise AuthError("GitHub did not return a usable account.", 400)
        with self._lock:
            row = (self.db.execute(
                "SELECT * FROM users WHERE github_id = ?", (github_id,))
                or [None])[0]
            if row is None:
                row = (self.db.execute(
                    "SELECT * FROM users WHERE email = ?", (email,))
                    or [None])[0]
            if row is None:
                user_id = self.db.insert_id(
                    "INSERT INTO users (email, name, github_id, created_at)"
                    " VALUES (?, ?, ?, ?)",
                    (email, (name or "").strip()[:80], github_id,
                     time.time()))
            else:
                user_id = row["id"]
                self.db.execute(
                    "UPDATE users SET github_id = ?,"
                    " name = CASE WHEN name = '' THEN ? ELSE name END"
                    " WHERE id = ?",
                    (github_id, (name or "").strip()[:80], user_id))
            row = (self.db.execute(
                "SELECT * FROM users WHERE id = ?", (user_id,)) or [None])[0]
        self._check_blocked(row)
        return self._public(row)

    # -- sessions --------------------------------------------------------------
    def create_session(self, user_id: int) -> str:
        token = secrets.token_urlsafe(32)
        now = time.time()
        with self._lock:
            row = (self.db.execute(
                "SELECT blocked FROM users WHERE id = ?", (user_id,))
                or [None])[0]
            self._check_blocked(row)
            self.db.execute(
                "DELETE FROM sessions WHERE expires_at < ?", (now,))
            self.db.execute(
                "INSERT INTO sessions (token_hash, user_id, created_at,"
                " expires_at) VALUES (?, ?, ?, ?)",
                (_token_hash(token), user_id, now, now + SESSION_TTL_SECONDS))
        return token

    def user_for_token(self, token: str | None) -> dict | None:
        if not token:
            return None
        with self._lock:
            rows = self.db.execute(
                "SELECT u.* FROM sessions s JOIN users u ON u.id = s.user_id"
                " WHERE s.token_hash = ? AND s.expires_at > ?",
                (_token_hash(token), time.time()))
            row = rows[0] if rows else None
        if row is None or row.get("blocked"):
            return None
        return self._public(row)

    def user_exists(self, email: str) -> bool:
        email = (email or "").strip().lower()
        if not email:
            return False
        rows = self.db.execute(
            "SELECT id FROM users WHERE email = ?", (email,))
        return bool(rows)

    def verify_otp(self, email: str, code: str) -> bool:
        """Check a reset code without consuming it (reset does that)."""
        email = (email or "").strip().lower()
        code = (code or "").strip()
        if not email or not code:
            return False
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS password_resets ("
            "token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL,"
            " expires_at DOUBLE PRECISION NOT NULL)" if self.db.pg else
            "CREATE TABLE IF NOT EXISTS password_resets ("
            "token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL,"
            " expires_at REAL NOT NULL)")
        rows = self.db.execute(
            "SELECT user_id FROM password_resets"
            " WHERE token_hash = ? AND expires_at > ?",
            (_token_hash(email + ":" + code), time.time()))
        return bool(rows)

    def create_reset_token(self, email: str) -> str | None:
        email = (email or "").strip().lower()
        rows = self.db.execute(
            "SELECT id FROM users WHERE email = ?", (email,))
        if not rows:
            return None
        token = secrets.token_urlsafe(32)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS password_resets ("
            "token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL,"
            " expires_at DOUBLE PRECISION NOT NULL)" if self.db.pg else
            "CREATE TABLE IF NOT EXISTS password_resets ("
            "token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL,"
            " expires_at REAL NOT NULL)")
        self.db.execute(
            "INSERT INTO password_resets (token_hash, user_id, expires_at)"
            " VALUES (?, ?, ?)",
            (_token_hash(token), rows[0]["id"], time.time() + 3600))
        return token

    def create_otp(self, email: str) -> str | None:
        """6-digit code for password reset, 10-minute expiry."""
        email = (email or "").strip().lower()
        rows = self.db.execute(
            "SELECT id FROM users WHERE email = ?", (email,))
        if not rows:
            return None
        code = f"{secrets.randbelow(1000000):06d}"
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS password_resets ("
            "token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL,"
            " expires_at DOUBLE PRECISION NOT NULL)" if self.db.pg else
            "CREATE TABLE IF NOT EXISTS password_resets ("
            "token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL,"
            " expires_at REAL NOT NULL)")
        self.db.execute(
            "DELETE FROM password_resets WHERE user_id = ?",
            (rows[0]["id"],))
        self.db.execute(
            "INSERT INTO password_resets (token_hash, user_id, expires_at)"
            " VALUES (?, ?, ?)",
            (_token_hash(email + ":" + code), rows[0]["id"],
             time.time() + 600))
        return code

    def _login_otp_table(self) -> None:
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS login_otps ("
            "token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL,"
            " expires_at DOUBLE PRECISION NOT NULL)" if self.db.pg else
            "CREATE TABLE IF NOT EXISTS login_otps ("
            "token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL,"
            " expires_at REAL NOT NULL)")

    def create_login_otp(self, email: str) -> str | None:
        """6-digit email login code, 10-minute expiry. Separate table
        from password resets so a login code can never reset a
        password, or the other way round."""
        email = (email or "").strip().lower()
        rows = self.db.execute(
            "SELECT id FROM users WHERE email = ?", (email,))
        if not rows:
            return None
        code = f"{secrets.randbelow(1000000):06d}"
        self._login_otp_table()
        self.db.execute(
            "DELETE FROM login_otps WHERE user_id = ?", (rows[0]["id"],))
        self.db.execute(
            "INSERT INTO login_otps (token_hash, user_id, expires_at)"
            " VALUES (?, ?, ?)",
            (_token_hash("login:" + email + ":" + code), rows[0]["id"],
             time.time() + 600))
        return code

    def login_with_otp(self, email: str, code: str) -> dict | None:
        email = (email or "").strip().lower()
        code = (code or "").strip()
        if not email or not code:
            return None
        self._login_otp_table()
        token = _token_hash("login:" + email + ":" + code)
        rows = self.db.execute(
            "SELECT user_id FROM login_otps"
            " WHERE token_hash = ? AND expires_at > ?",
            (token, time.time()))
        if not rows:
            return None
        self.db.execute(
            "DELETE FROM login_otps WHERE token_hash = ?", (token,))
        user = (self.db.execute(
            "SELECT * FROM users WHERE id = ?", (rows[0]["user_id"],))
            or [None])[0]
        self._check_blocked(user)
        return self._public(user) if user else None

    def reset_with_otp(self, email: str, code: str,
                       new_password: str) -> bool:
        email = (email or "").strip().lower()
        return self.reset_password(email + ":" + (code or "").strip(),
                                   new_password)

    def reset_password(self, token: str, new_password: str) -> bool:
        validate_password(new_password)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS password_resets ("
            "token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL,"
            " expires_at DOUBLE PRECISION NOT NULL)" if self.db.pg else
            "CREATE TABLE IF NOT EXISTS password_resets ("
            "token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL,"
            " expires_at REAL NOT NULL)")
        rows = self.db.execute(
            "SELECT user_id FROM password_resets"
            " WHERE token_hash = ? AND expires_at > ?",
            (_token_hash(token or ""), time.time()))
        if not rows:
            return False
        self.db.execute(
            "UPDATE users SET password_hash = ? WHERE id = ?",
            (_hash_password(new_password), rows[0]["user_id"]))
        self.db.execute(
            "DELETE FROM password_resets WHERE token_hash = ?",
            (_token_hash(token),))
        self.db.execute(
            "DELETE FROM sessions WHERE user_id = ?",
            (rows[0]["user_id"],))
        return True

    def _shared_table(self) -> None:
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS shared_chats ("
            "token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL,"
            " title TEXT NOT NULL, messages TEXT NOT NULL,"
            " created_at DOUBLE PRECISION NOT NULL)" if self.db.pg else
            "CREATE TABLE IF NOT EXISTS shared_chats ("
            "token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL,"
            " title TEXT NOT NULL, messages TEXT NOT NULL,"
            " created_at REAL NOT NULL)")

    def create_shared_chat(self, user_id: int, title: str,
                           messages: list) -> str:
        """Snapshot a chat behind an unguessable link. Anyone with
        the link can read it; only the hash is stored."""
        import json as _json
        token = secrets.token_urlsafe(24)
        self._shared_table()
        self.db.execute(
            "INSERT INTO shared_chats (token_hash, user_id, title,"
            " messages, created_at) VALUES (?, ?, ?, ?, ?)",
            (_token_hash(token), user_id, (title or "Shared chat")[:120],
             _json.dumps(messages[-60:]), time.time()))
        return token

    def get_shared_chat(self, token: str) -> dict | None:
        import json as _json
        if not token:
            return None
        self._shared_table()
        rows = self.db.execute(
            "SELECT title, messages FROM shared_chats"
            " WHERE token_hash = ?", (_token_hash(token),))
        if not rows:
            return None
        return {"title": rows[0]["title"],
                "messages": _json.loads(rows[0]["messages"])}

    def list_users(self) -> list[dict]:
        rows = self.db.execute(
            "SELECT * FROM users ORDER BY id")
        return [self._public(r) for r in rows]

    def get_user(self, user_id: int) -> dict | None:
        rows = self.db.execute(
            "SELECT * FROM users WHERE id = ?", (user_id,))
        return self._public(rows[0]) if rows else None

    def set_blocked(self, user_id: int, blocked: bool) -> dict | None:
        """Block/unblock an account. Blocking also ends every live
        session, so the user is signed out everywhere at once."""
        with self._lock:
            self.db.execute(
                "UPDATE users SET blocked = ? WHERE id = ?",
                (1 if blocked else 0, user_id))
            if blocked:
                self.db.execute(
                    "DELETE FROM sessions WHERE user_id = ?", (user_id,))
            rows = self.db.execute(
                "SELECT * FROM users WHERE id = ?", (user_id,))
        return self._public(rows[0]) if rows else None

    def user_session_count(self, user_id: int) -> int:
        rows = self.db.execute(
            "SELECT COUNT(*) AS n FROM sessions"
            " WHERE user_id = ? AND expires_at > ?",
            (user_id, time.time()))
        return rows[0]["n"] if rows else 0

    def admin_counts(self) -> dict:
        self._shared_table()
        shared = self.db.execute(
            "SELECT COUNT(*) AS n FROM shared_chats")
        sessions = self.db.execute(
            "SELECT COUNT(*) AS n FROM sessions WHERE expires_at > ?",
            (time.time(),))
        return {"shared_chats": shared[0]["n"] if shared else 0,
                "active_sessions": sessions[0]["n"] if sessions else 0}

    def delete_session(self, token: str | None) -> None:
        if not token:
            return
        with self._lock:
            self.db.execute(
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


# -- GitHub OAuth ----------------------------------------------------------------

def github_enabled() -> bool:
    return bool(os.environ.get("GITHUB_CLIENT_ID")
                and os.environ.get("GITHUB_CLIENT_SECRET"))


def github_auth_url(redirect_uri: str, state: str) -> str:
    params = {
        "client_id": os.environ["GITHUB_CLIENT_ID"],
        "redirect_uri": redirect_uri,
        "scope": "read:user user:email",
        "state": state,
    }
    return ("https://github.com/login/oauth/authorize?"
            + urllib.parse.urlencode(params))


def github_exchange_code(code: str, redirect_uri: str) -> dict:
    """Swap the code for a token, then fetch profile + verified email."""
    body = urllib.parse.urlencode({
        "code": code,
        "client_id": os.environ["GITHUB_CLIENT_ID"],
        "client_secret": os.environ["GITHUB_CLIENT_SECRET"],
        "redirect_uri": redirect_uri,
    }).encode()
    request = urllib.request.Request(
        "https://github.com/login/oauth/access_token", data=body,
        headers={"Content-Type": "application/x-www-form-urlencoded",
                 "Accept": "application/json",
                 "User-Agent": "StudyMate/1.0"})
    with urllib.request.urlopen(request, timeout=20) as response:
        tokens = json.loads(response.read())
    access_token = tokens.get("access_token")
    if not access_token:
        raise AuthError("GitHub sign-in failed. Try again.", 400)
    headers = {"Authorization": f"Bearer {access_token}",
               "Accept": "application/vnd.github+json",
               "User-Agent": "StudyMate/1.0"}
    request = urllib.request.Request("https://api.github.com/user",
                                     headers=headers)
    with urllib.request.urlopen(request, timeout=20) as response:
        profile = json.loads(response.read())
    email = profile.get("email") or ""
    if not email:
        request = urllib.request.Request(
            "https://api.github.com/user/emails", headers=headers)
        with urllib.request.urlopen(request, timeout=20) as response:
            emails = json.loads(response.read())
        for entry in emails:
            if entry.get("primary") and entry.get("verified"):
                email = entry.get("email", "")
                break
    return {"id": str(profile.get("id", "")), "email": email,
            "name": profile.get("name") or profile.get("login", "")}
