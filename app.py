"""AI Study Assistant — web server (Python standard library only).

Run:  python3 app.py            ->  http://localhost:8000
      py app.py                 (Windows)

Multi-user: register/login with email + password, or Google sign-in when
GOOGLE_CLIENT_ID / GOOGLE_CLIENT_SECRET are set. Every account gets its
own private workspace (library, history, flashcards, progress) under
<data dir>/users/<user_id>/ — one user's documents are never visible to
another. All /api/* endpoints require a session cookie.

Features: hybrid retrieval (TF-IDF + embeddings/FAISS) with cross-encoder
re-ranking, cited answers with confidence, chat history with follow-up
question rewriting, answer modes (standard / ELI5 / exam / one-liner),
streaming answers, summary, flashcards with SM-2 spaced repetition,
quiz with weak-topic tracking, timed mock tests, exports (Anki/Markdown),
PDF/DOCX/PPTX/TXT/MD uploads, OCR for scanned material, YouTube lecture
transcripts, and a persistent per-user library that survives restarts.

Optional packages:
  pip install -r requirements-embeddings.txt   # FAISS + embeddings (+pypdf)
  pip install pytesseract pdf2image Pillow     # OCR (+ tesseract/poppler)
  pip install youtube-transcript-api           # YouTube captions
Set OPENAI_API_KEY / GROQ_API_KEY / GEMINI_API_KEY / XAI_API_KEY to switch
from extractive answers to LLM-generated ones.
"""
from __future__ import annotations

import base64
import io
import json
import os
import secrets
import threading
import time
import uuid
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlencode, urlparse
from urllib.request import Request, urlopen

import auth
import guardrails
import icons
import ingest
import study
from rag import StudyAssistant
from store import Store

ROOT = Path(__file__).parent


def _turnstile_site_key() -> str:
    return os.environ.get("TURNSTILE_SITE_KEY", "").strip()


def _verify_turnstile(token: str, remote_ip: str = "") -> bool:
    """Cloudflare Turnstile check. Inert until TURNSTILE_SECRET_KEY is
    set in the host environment, so login never breaks before setup."""
    secret = os.environ.get("TURNSTILE_SECRET_KEY", "").strip()
    if not secret:
        return True
    if not token:
        return False
    try:
        data = urlencode({"secret": secret, "response": token,
                          "remoteip": remote_ip}).encode()
        request = Request(
            "https://challenges.cloudflare.com/turnstile/v0/siteverify",
            data=data, headers={"User-Agent": "StudyMate/1.0"})
        with urlopen(request, timeout=10) as response:
            return bool(json.loads(response.read()).get("success"))
    except Exception:
        return False


def _data_dir() -> Path:
    return Path(os.environ.get("STUDY_MATE_DATA_DIR", "studymate_data"))


class Workspace:
    """One user's private StudyMate: library + history + SRS + progress.

    State lives in users/<user_id>/state.json under the data directory.
    The pre-login shared library (state.json at the data root) is legacy:
    it is left untouched and never exposed to any account.
    """

    def __init__(self, user_id: int, data_dir: Path):
        self.user_id = user_id
        self.lock = threading.RLock()
        self.assistant = StudyAssistant()
        self.store = Store(str(data_dir / "users" / str(user_id)), user_id=user_id)
        self.srs = study.SpacedRepetition(self.store.state["srs"])
        self.progress = study.ProgressTracker(self.store.state["progress"])
        # Uploaded documents are NOT saved: they live in memory for
        # 20 minutes, then expire. Only chats are kept in the DB.
        self.doc_added_at: dict[str, float] = {}

    def persist_library(self) -> None:
        now = time.time()
        for doc_id in self.assistant.documents:
            self.doc_added_at.setdefault(doc_id, now)
        self.store.state["documents"] = []
        self.store.save()

    def expire_documents(self) -> None:
        cutoff = time.time() - 20 * 60
        for doc_id, added in list(self.doc_added_at.items()):
            if added < cutoff:
                self.assistant.remove_document(doc_id)
                del self.doc_added_at[doc_id]

    def stats(self) -> dict:
        self.expire_documents()
        return {**self.assistant.stats(),
                "observability": guardrails.METRICS.snapshot(),
                "history_length": len(self.store.state["history"]),
                "progress": self.progress.report()}


# Runtime state, (re)built by configure() so tests can point the server
# at a throwaway data directory.
DATA_DIR = _data_dir()
auth_db = auth.AuthDB(DATA_DIR)
_workspaces: dict[int, Workspace] = {}
_workspaces_lock = threading.Lock()

# Background jobs for slow ingestion (scanned-PDF OCR). A 15-page scan
# can take minutes on a free-tier CPU — far past any proxy timeout —
# so the upload returns immediately and the UI polls for completion.
# Each job is tied to the user who started it.
jobs: dict[str, dict] = {}


def configure(data_dir: str | Path | None = None) -> None:
    """Point auth + workspaces at a data directory (used by tests)."""
    global DATA_DIR, auth_db
    DATA_DIR = Path(data_dir) if data_dir else _data_dir()
    auth_db = auth.AuthDB(DATA_DIR)
    with _workspaces_lock:
        _workspaces.clear()
    jobs.clear()


def workspace_for(user_id: int) -> Workspace:
    with _workspaces_lock:
        workspace = _workspaces.get(user_id)
        if workspace is None:
            workspace = Workspace(user_id, DATA_DIR)
            _workspaces[user_id] = workspace
        return workspace


def _run_upload_job(job_id: str, user_id: int, name: str, body: dict) -> None:
    try:
        pages = extract_upload(name, body)
        if not any(p.strip() for p in pages):
            raise RuntimeError("No readable text found in that file.")
        workspace = workspace_for(user_id)
        with workspace.lock:
            doc = workspace.assistant.add_document(name, pages)
            workspace.persist_library()
        jobs[job_id] = {"status": "done", "user_id": user_id,
                        "added": doc.name, "pages": len(doc.pages),
                        "chunks": len(doc.chunks)}
    except Exception as exc:
        jobs[job_id] = {"status": "error", "user_id": user_id,
                        "error": str(exc)}


def _send_otp_email(email: str, code: str, purpose: str = "reset") -> bool:
    """Brevo HTTP API (Render free blocks SMTP ports)."""
    import urllib.request
    key = os.environ.get("BREVO_API_KEY", "")
    if not key:
        globals()["LAST_SMTP_ERROR"] = "BREVO_API_KEY not set"
        return False
    payload = json.dumps({
        "sender": {"email": os.environ.get("SMTP_FROM",
                                           "studymate@localhost"),
                   "name": "StudyMate"},
        "to": [{"email": email}],
        "subject": f"{code} is your StudyMate "
                   f"{'login' if purpose == 'login' else 'reset'} code",
        "textContent": (f"Your StudyMate "
                        f"{'login' if purpose == 'login' else 'password reset'} "
                        f"code is {code}.\n"
                        "It expires in 10 minutes. If you did not ask "
                        "for this, ignore this email."),
    }).encode()
    req = urllib.request.Request(
        "https://api.brevo.com/v3/smtp/email", data=payload,
        headers={"api-key": key, "Content-Type": "application/json",
                 "User-Agent": "StudyMate/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.status in (200, 201)
    except Exception as exc:
        detail = ""
        try:
            detail = exc.read().decode()[:200]
        except Exception:
            pass
        globals()["LAST_SMTP_ERROR"] = f"{type(exc).__name__}: {exc} {detail}"
        print(f"otp email failed: {exc} {detail}", flush=True)
        return False


def _send_reset_email(email: str, token: str) -> bool:
    import smtplib
    from email.message import EmailMessage
    try:
        msg = EmailMessage()
        msg["Subject"] = "Reset your StudyMate password"
        msg["From"] = os.environ.get("SMTP_FROM", "studymate@localhost")
        msg["To"] = email
        base = os.environ.get("APP_URL", "https://studymate-vc79.onrender.com")
        msg.set_content(
            f"Reset your password within 1 hour:\n{base}/#/reset?token={token}")
        with smtplib.SMTP(os.environ["SMTP_HOST"],
                          int(os.environ.get("SMTP_PORT", "587")),
                          timeout=20) as smtp:
            smtp.starttls()
            if os.environ.get("SMTP_USER"):
                smtp.login(os.environ["SMTP_USER"],
                           os.environ.get("SMTP_PASSWORD", ""))
            smtp.send_message(msg)
        return True
    except Exception as exc:
        print(f"reset email failed: {exc}", flush=True)
        return False


def _current_chat(state):
    """The chat open in the window, not just the newest one."""
    chats = state.get("chats", [])
    cid = state.get("current_chat_id")
    return next((c for c in chats if c["id"] == cid),
                chats[0] if chats else None)


def _save_turn(workspace, question: str, answer: str) -> None:
    """Keep the chat (not the files) in the database."""
    state = workspace.store.state
    state["history"] = (state["history"] + [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer}])[-40:]
    chats = state.setdefault("chats", [])
    if not chats:
        chats.insert(0, {"id": uuid.uuid4().hex[:12],
                         "title": question[:48], "messages": []})
    chat = _current_chat(state)
    state["current_chat_id"] = chat["id"]
    if chat["title"] == "New chat":
        chat["title"] = question[:48]
    chat["messages"] = (chat["messages"] + [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer}])[-60:]
    workspace.store.save()


def _memory_context(workspace) -> str:
    """Recent topics from the student's other chats, so a new chat
    still remembers what they were studying. Same user only; the
    current chat is excluded because its history is sent separately."""
    state = workspace.store.state
    current = _current_chat(state)
    chats = [c for c in state.get("chats", [])
             if current is None or c["id"] != current["id"]][:4]
    lines = []
    for chat in chats:
        messages = chat.get("messages", [])
        pairs = [(messages[i].get("content", ""),
                  messages[i + 1].get("content", ""))
                 for i in range(0, len(messages) - 1, 2)
                 if messages[i].get("role") == "user"]
        for question, answer in pairs[-2:]:
            lines.append(
                f"- Asked: {question[:160]} | "
                f"Answer covered: {answer[:200]}")
    if not lines:
        return ""
    return ("Memory from this student's earlier chats (use it when "
            "the question refers back to something, e.g. 'that "
            "topic' or 'continue'; do not recite it unprompted):\n"
            + "\n".join(lines[-6:]))


def _open_pdf(data: bytes, password: str = ""):
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted:
        # Many PDFs are "protected" with an empty password; try that
        # first, then the password the user typed.
        if not reader.decrypt("") and not (password and reader.decrypt(password)):
            raise RuntimeError(
                "PDF_PASSWORD" if not password else
                "That password did not open this PDF — try again.")
    return reader


def pdf_text_pages(data: bytes, password: str = "") -> list[str] | None:
    """Text-layer pages, or None if the PDF is scanned (needs OCR)."""
    try:
        reader = _open_pdf(data, password)
    except ImportError:
        return None
    pages = [(page.extract_text() or "") for page in reader.pages]
    return pages if any(p.strip() for p in pages) else None


def extract_pdf_pages(data: bytes, password: str = "") -> list[str]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError(
            "PDF support needs the pypdf package: run `py -m pip install pypdf` on Windows (or `python3 -m pip install pypdf`), "
            "or upload .txt/.md notes instead."
        ) from exc
    reader = _open_pdf(data, password)
    pages = [(page.extract_text() or "") for page in reader.pages]
    if not any(page.strip() for page in pages):
        # Scanned PDF with no text layer -> OCR fallback.
        pages = ingest.ocr_pdf_pages(data)
    return pages


def _describe_image(data: bytes, name: str) -> str:
    """Vision model describes the photo so questions can be asked."""
    key = os.environ.get("GROQ_API_KEY", "")
    if not key:
        return ""
    import urllib.request
    mime = ("image/png" if name.endswith(".png") else
            "image/webp" if name.endswith(".webp") else "image/jpeg")
    # Groq retired llama-4-scout (vision) on 2026-07-17; the
    # current multimodal model is qwen/qwen3.8-27b.
    payload = json.dumps({
        "model": os.environ.get("VISION_MODEL", "qwen/qwen3.8-27b"),
        "messages": [{"role": "user", "content": [
            {"type": "text", "text":
             "Describe this image in detail for a student: what it "
             "shows, the subject, any diagram labels, and what can "
             "be learned from it."},
            {"type": "image_url", "image_url": {"url":
             f"data:{mime};base64," + base64.b64encode(data).decode()}},
        ]}],
    }).encode()
    req = urllib.request.Request(
        "https://api.groq.com/openai/v1/chat/completions", data=payload,
        headers={"Authorization": f"Bearer {key}",
                 "Content-Type": "application/json",
                 "User-Agent": "StudyMate/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=40) as resp:
            data_out = json.loads(resp.read())
        return data_out["choices"][0]["message"]["content"]
    except Exception as exc:
        print(f"vision failed: {exc}", flush=True)
        return ""


def extract_upload(name: str, body: dict) -> list[str]:
    lower = name.lower()
    if lower.endswith((".txt", ".md")) and "text" in body:
        return [body.get("text", "")]
    data = base64.b64decode(body["data_base64"])
    if lower.endswith(".pdf"):
        return extract_pdf_pages(data, body.get("pdf_password", ""))
    if lower.endswith(".docx"):
        return ingest.extract_docx_pages(data)
    if lower.endswith(".pptx"):
        return ingest.extract_pptx_pages(data)
    if lower.endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp")):
        described = _describe_image(data, lower)
        text = ingest.ocr_image(data)
        if described and text.strip():
            return [described + "\n\nText in image:\n" + text]
        if described:
            return [described]
        if text.strip():
            return [text]
        return ["This image could not be read. Try a clearer photo."]
    return [data.decode("utf-8", "ignore")]


class _TooLarge(Exception):
    pass


_rate: dict[str, list[float]] = {}
_rate_lock = threading.Lock()


def _rate_limited(key: str, limit: int, window: float = 600) -> bool:
    now = time.time()
    with _rate_lock:
        hits = [t for t in _rate.get(key, []) if now - t < window]
        if len(hits) >= limit:
            _rate[key] = hits
            return True
        hits.append(now)
        _rate[key] = hits
        return False


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # keep the console clean
        pass

    # -- helpers -------------------------------------------------------------
    def _send_json(self, payload: dict, status: int = 200,
                   headers: dict | None = None) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _send_text(self, text: str, content_type: str, filename: str) -> None:
        body = text.encode()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Disposition",
                         f'attachment; filename="{filename}"')
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _redirect(self, location: str, headers: dict | None = None) -> None:
        self.send_response(302)
        self.send_header("Location", location)
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        if length > 15 * 1024 * 1024:
            raise _TooLarge()
        return json.loads(self.rfile.read(length) or b"{}")

    # -- auth helpers ----------------------------------------------------------
    def _cookies(self) -> dict:
        jar = SimpleCookie()
        try:
            jar.load(self.headers.get("Cookie", ""))
        except Exception:
            return {}
        return {key: morsel.value for key, morsel in jar.items()}

    def _is_https(self) -> bool:
        forwarded = self.headers.get("X-Forwarded-Proto", "")
        return forwarded.split(",")[0].strip().lower() == "https"

    def _cookie_header(self, name: str, value: str, max_age: int) -> str:
        parts = [f"{name}={value}", "Path=/", f"Max-Age={max_age}",
                 "HttpOnly", "SameSite=Lax"]
        if self._is_https():
            parts.append("Secure")
        return "; ".join(parts)

    def _session_cookie(self, token: str) -> dict:
        return {"Set-Cookie": self._cookie_header(
            auth.SESSION_COOKIE, token, auth.SESSION_TTL_SECONDS)}

    def _current_user(self) -> dict | None:
        return auth_db.user_for_token(
            self._cookies().get(auth.SESSION_COOKIE))

    def _require_user(self) -> dict | None:
        user = self._current_user()
        if user is None:
            self._send_json({"error": "Please log in first."}, 401)
        return user

    @staticmethod
    def _is_admin(user) -> bool:
        if not user:
            return False
        admins = os.environ.get(
            "ADMIN_EMAILS", "naman.2004.sh@gmail.com")
        return user.get("email", "").lower() in {
            e.strip().lower() for e in admins.split(",") if e.strip()}

    def _login_response(self, user: dict, status: int = 200) -> None:
        token = auth_db.create_session(user["id"])
        user = {**user, "is_admin": self._is_admin(user)}
        self._send_json({"user": user}, status,
                        headers=self._session_cookie(token))

    def _google_redirect_uri(self) -> str:
        override = os.environ.get("GOOGLE_REDIRECT_URI")
        if override:
            return override
        proto = "https" if self._is_https() else "http"
        host = self.headers.get("Host", "localhost:8000")
        return f"{proto}://{host}/auth/google/callback"

    # -- GET -------------------------------------------------------------------
    def do_GET(self):
        parsed = urlparse(self.path)
        path, query = parsed.path, parse_qs(parsed.query)
        try:
            if path in ("/", "/index.html"):
                html = (ROOT / "static" / "index.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
            elif path in ("/manifest.json", "/sw.js", "/favicon.ico") or (
                    path.startswith("/icons/")
                    and path.endswith(".png")
                    and "/" not in path[len("/icons/"):]):
                if path == "/favicon.ico":
                    data = icons.icon_bytes("icon-32.png")
                elif path.startswith("/icons/"):
                    data = icons.icon_bytes(path[len("/icons/"):])
                    if data is None:
                        self._send_json({"error": "not found"}, 404)
                        return
                else:
                    asset = ROOT / "static" / path.lstrip("/")
                    if not asset.is_file():
                        self._send_json({"error": "not found"}, 404)
                        return
                    data = asset.read_bytes()
                kind = ("application/manifest+json"
                        if path.endswith(".json")
                        else "text/javascript; charset=utf-8"
                        if path.endswith(".js") else "image/png")
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "public, max-age=86400")
                self.end_headers()
                self.wfile.write(data)
            elif path.startswith("/api/shared/"):
                shared = auth_db.get_shared_chat(
                    path[len("/api/shared/"):])
                if shared is None:
                    self._send_json({"error": "This share link is "
                                              "not valid."}, 404)
                else:
                    self._send_json(shared)
            elif path == "/auth/config":
                self._send_json({"google_enabled": auth.google_enabled(),
                                 "github_enabled": auth.github_enabled(),
                                 "turnstile_site_key": _turnstile_site_key()})
            elif path == "/auth/me":
                user = self._current_user()
                if user:
                    user = {**user, "is_admin": self._is_admin(user)}
                self._send_json({"user": user,
                                 "google_enabled": auth.google_enabled(),
                                 "github_enabled": auth.github_enabled(),
                                 "turnstile_site_key": _turnstile_site_key()},
                                200 if user else 401)
            elif path == "/auth/google":
                self._google_start()
            elif path == "/auth/google/callback":
                self._google_callback(query)
            elif path == "/auth/github":
                self._github_start()
            elif path == "/auth/github/callback":
                self._github_callback(query)
            elif path.startswith("/api/"):
                user = self._require_user()
                if user is not None:
                    workspace = workspace_for(user["id"])
                    with workspace.lock:
                        self._api_get(path, query, user, workspace)
            else:
                self._send_json({"error": "not found"}, 404)
        except _TooLarge:
            self._send_json({"error": "Request too large."}, 413)
        except auth.AuthError as exc:
            self._send_json({"error": str(exc)}, exc.status)
        except Exception as exc:
            self._send_json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    def _google_start(self) -> None:
        if not auth.google_enabled():
            return self._redirect("/?auth_error=" + quote(
                "Google sign-in is not configured on this server yet."))
        state = secrets.token_urlsafe(24)
        url = auth.google_auth_url(self._google_redirect_uri(), state)
        self._redirect(url, headers={"Set-Cookie": self._cookie_header(
            "studymate_oauth_state", state, 600)})

    def _google_callback(self, query: dict) -> None:
        def fail(message: str) -> None:
            self._redirect("/?auth_error=" + quote(message))

        if not auth.google_enabled():
            return fail("Google sign-in is not configured on this server yet.")
        if query.get("error"):
            return fail("Google sign-in was cancelled.")
        state = query.get("state", [""])[0]
        expected = self._cookies().get("studymate_oauth_state", "")
        if not state or not secrets.compare_digest(state, expected):
            return fail("Google sign-in could not be verified. Try again.")
        code = query.get("code", [""])[0]
        if not code:
            return fail("Google sign-in failed. Try again.")
        try:
            profile = auth.google_exchange_code(
                code, self._google_redirect_uri())
            user = auth_db.upsert_google_user(
                profile.get("sub", ""), profile.get("email", ""),
                profile.get("name", ""))
        except auth.AuthError as exc:
            return fail(str(exc))
        except Exception:
            return fail("Google sign-in failed. Try again.")
        token = auth_db.create_session(user["id"])
        self.send_response(302)
        self.send_header("Location", "/")
        self.send_header("Set-Cookie", self._cookie_header(
            auth.SESSION_COOKIE, token, auth.SESSION_TTL_SECONDS))
        self.send_header("Set-Cookie", self._cookie_header(
            "studymate_oauth_state", "", 0))
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _github_redirect_uri(self) -> str:
        override = os.environ.get("GITHUB_REDIRECT_URI")
        if override:
            return override
        proto = "https" if self._is_https() else "http"
        host = self.headers.get("Host", "localhost:8000")
        return f"{proto}://{host}/auth/github/callback"

    def _github_start(self) -> None:
        if not auth.github_enabled():
            return self._redirect("/?auth_error=" + quote(
                "GitHub sign-in is not configured on this server yet."))
        state = secrets.token_urlsafe(24)
        url = auth.github_auth_url(self._github_redirect_uri(), state)
        self._redirect(url, headers={"Set-Cookie": self._cookie_header(
            "studymate_oauth_state", state, 600)})

    def _github_callback(self, query: dict) -> None:
        def fail(message: str) -> None:
            self._redirect("/?auth_error=" + quote(message))

        if not auth.github_enabled():
            return fail("GitHub sign-in is not configured on this server yet.")
        if query.get("error"):
            return fail("GitHub sign-in was cancelled.")
        state = query.get("state", [""])[0]
        expected = self._cookies().get("studymate_oauth_state", "")
        if not state or not secrets.compare_digest(state, expected):
            return fail("GitHub sign-in could not be verified. Try again.")
        code = query.get("code", [""])[0]
        if not code:
            return fail("GitHub sign-in failed. Try again.")
        try:
            profile = auth.github_exchange_code(
                code, self._github_redirect_uri())
            user = auth_db.upsert_github_user(
                profile.get("id", ""), profile.get("email", ""),
                profile.get("name", ""))
        except auth.AuthError as exc:
            return fail(str(exc))
        except Exception:
            return fail("GitHub sign-in failed. Try again.")
        token = auth_db.create_session(user["id"])
        self.send_response(302)
        self.send_header("Location", "/")
        self.send_header("Set-Cookie", self._cookie_header(
            auth.SESSION_COOKIE, token, auth.SESSION_TTL_SECONDS))
        self.send_header("Set-Cookie", self._cookie_header(
            "studymate_oauth_state", "", 0))
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _api_get(self, path: str, query: dict, user: dict,
                 workspace: Workspace) -> None:
        assistant, store = workspace.assistant, workspace.store
        if path == "/api/stats":
            self._send_json(workspace.stats())
        elif path == "/api/job":
            job = jobs.get(query.get("id", [""])[0])
            if job is None or job.get("user_id") != user["id"]:
                self._send_json({"error": "unknown job"}, 404)
            elif job["status"] == "done":
                self._send_json({**job, **workspace.stats()})
            else:
                self._send_json({k: v for k, v in job.items()
                                 if k != "user_id"})
        elif path == "/api/summary":
            self._send_json(assistant.summary(
                lang=query.get("lang", ["original"])[0],
                source_id=query.get("source", [None])[0] or None))
        elif path == "/api/languages":
            import translate as tr
            self._send_json({"languages": tr.LANGUAGES})
        elif path == "/api/flashcards":
            cards = workspace.srs.annotate(assistant.flashcards(count=20))
            self._send_json({"cards": cards,
                             "due": sum(1 for c in cards if c["due"])})
        elif path == "/api/quiz":
            count = int(query.get("count", ["5"])[0])
            self._send_json({"questions": assistant.quiz(count=count)})
        elif path == "/api/mock":
            count = int(query.get("count", ["10"])[0])
            minutes = int(query.get("minutes", ["10"])[0])
            self._send_json({"questions": assistant.quiz(count=count, seed=7),
                             "minutes": minutes})
        elif path == "/api/history":
            self._send_json({"history": store.state["history"]})
        elif path == "/api/chats":
            self._send_json({"chats": [
                {"id": c["id"], "title": c["title"]}
                for c in store.state.get("chats", [])]})
        elif path == "/api/chat":
            cid = query.get("id", [""])[0]
            chat = next((c for c in store.state.get("chats", [])
                         if c["id"] == cid), None)
            if chat is not None:
                # Opening a chat makes it the current one: new
                # questions and Share act on this window only.
                store.state["current_chat_id"] = chat["id"]
                store.state["history"] = chat["messages"][-40:]
                store.save()
            self._send_json({"chat": chat})
        elif path == "/api/admin":
            if not self._is_admin(self._current_user()):
                self._send_json({"error": "Admins only."}, 403)
                return
            users = []
            total_chats = total_questions = 0
            for u in auth_db.list_users():
                state = workspace_for(u["id"]).store.state
                chats = state.get("chats", [])
                questions = sum(
                    1 for c in chats for m in c.get("messages", [])
                    if m.get("role") == "user")
                total_chats += len(chats)
                total_questions += questions
                users.append({**u, "chats": len(chats),
                              "questions": questions})
            self._send_json({
                "users": users,
                "totals": {"users": len(users), "chats": total_chats,
                           "questions": total_questions,
                           **auth_db.admin_counts()},
                "observability": guardrails.METRICS.snapshot()})
        elif path.startswith("/api/admin/users/"):
            if not self._is_admin(user):
                self._send_json({"error": "Admins only."}, 403)
                return
            try:
                target_id = int(path[len("/api/admin/users/"):])
            except ValueError:
                self._send_json({"error": "not found"}, 404)
                return
            target = auth_db.get_user(target_id)
            if target is None:
                self._send_json({"error": "User not found."}, 404)
                return
            chats = workspace_for(target_id).store.state.get("chats", [])
            questions = sum(
                1 for c in chats for m in c.get("messages", [])
                if m.get("role") == "user")
            self._send_json({
                "user": {**target, "chats": len(chats),
                         "questions": questions,
                         "active_sessions":
                             auth_db.user_session_count(target_id)},
                "chats": [{"id": c.get("id"), "title": c.get("title"),
                           "messages": c.get("messages", [])}
                          for c in chats]})
        elif path == "/api/progress":
            self._send_json(workspace.progress.report())
        elif path == "/api/export":
            self._export(query, workspace)
        else:
            self._send_json({"error": "not found"}, 404)

    def _export(self, query: dict, workspace: Workspace) -> None:
        assistant = workspace.assistant
        kind = query.get("kind", ["summary"])[0]
        if kind == "flashcards":
            self._send_text(
                study.export_flashcards_anki(assistant.flashcards(count=50)),
                "text/tab-separated-values; charset=utf-8",
                "studymate-flashcards.txt")
        elif kind == "quiz":
            self._send_text(
                study.export_quiz_markdown(assistant.quiz(count=10)),
                "text/markdown; charset=utf-8", "studymate-quiz.md")
        else:
            self._send_text(
                study.export_summary_markdown(assistant.summary()),
                "text/markdown; charset=utf-8", "studymate-summary.md")

    # -- POST ------------------------------------------------------------------
    def do_POST(self):
        try:
            body = self._read_json()
            if self.path in ("/auth/register", "/auth/login"):
                if not _verify_turnstile(
                        body.get("turnstile_token", ""),
                        self.client_address[0]):
                    return self._send_json(
                        {"error": "Captcha check failed. "
                                  "Please try again."}, 400)
            if self.path == "/auth/register":
                user = auth_db.register(body.get("email", ""),
                                        body.get("password", ""),
                                        body.get("name", ""))
                return self._login_response(user, status=201)
            if self.path == "/auth/login":
                user = auth_db.authenticate(body.get("email", ""),
                                            body.get("password", ""))
                return self._login_response(user)
            if self.path == "/auth/profile":
                user = self._require_user()
                if user is None:
                    return
                updated = auth_db.update_profile(
                    user["id"], body.get("name", ""),
                    body.get("college", ""), body.get("course", ""),
                    body.get("year", ""))
                return self._send_json({"user": updated})
            if self.path == "/auth/login-otp/request":
                email = (body.get("email", "") or "").strip().lower()
                if not email:
                    return self._send_json({
                        "ok": False, "code": "no_email",
                        "message": "Enter your email first, then tap "
                                   "Log in with email code."}, 400)
                if not _verify_turnstile(
                        body.get("turnstile_token", ""),
                        self.client_address[0]):
                    return self._send_json(
                        {"error": "Captcha check failed. "
                                  "Please try again."}, 400)
                if _rate_limited(f"login-otp:{email}", 3):
                    return self._send_json(
                        {"error": "Too many requests. Try again later."}, 429)
                if not auth_db.user_exists(email):
                    return self._send_json({
                        "ok": False, "code": "no_account",
                        "message": "This email doesn't have an account. "
                                   "Check the email or create an account."},
                        404)
                if not os.environ.get("BREVO_API_KEY"):
                    return self._send_json({
                        "ok": False,
                        "message": "Email codes are not set up yet."})
                code = auth_db.create_login_otp(email)
                if code:
                    threading.Thread(
                        target=_send_otp_email,
                        args=(email, code, "login"), daemon=True).start()
                return self._send_json({
                    "ok": True,
                    "message": "A 6-digit login code is on its way "
                               "to your email."})
            if self.path == "/auth/login-otp/verify":
                email = (body.get("email", "") or "").strip().lower()
                if _rate_limited(f"login-otp-verify:{email}", 10):
                    return self._send_json(
                        {"error": "Too many attempts. Try again later."}, 429)
                user = auth_db.login_with_otp(email, body.get("code", ""))
                if user is None:
                    return self._send_json(
                        {"ok": False,
                         "message": "That code is wrong or expired. "
                                    "Check your email and try again."}, 400)
                return self._login_response(user)
            if self.path == "/auth/forgot":
                email = (body.get("email", "") or "").strip().lower()
                if not email:
                    return self._send_json({
                        "ok": False, "code": "no_email",
                        "message": "Enter the email you made your "
                                   "account with first."}, 400)
                if _rate_limited(f"forgot:{email}", 3):
                    return self._send_json(
                        {"error": "Too many requests. Try again later."}, 429)
                if not auth_db.user_exists(email):
                    return self._send_json({
                        "ok": False, "code": "no_account",
                        "message": "This email doesn't have an account. "
                                   "Check the email or create an account."},
                        404)
                if not os.environ.get("BREVO_API_KEY"):
                    return self._send_json({
                        "ok": False,
                        "message": "Password reset by email is not "
                                   "set up yet."})
                code = auth_db.create_otp(email)
                if code:
                    threading.Thread(
                        target=_send_otp_email, args=(email, code),
                        daemon=True).start()
                return self._send_json({
                    "ok": True,
                    "message": "A 6-digit code is on its way to "
                               "your email."})
            if self.path == "/auth/verify-code":
                email = (body.get("email", "") or "").strip().lower()
                if _rate_limited(f"verify:{email}", 10):
                    return self._send_json(
                        {"error": "Too many attempts. Try again later."}, 429)
                ok = auth_db.verify_otp(email, body.get("code", ""))
                return self._send_json(
                    {"ok": ok,
                     "message": "Code verified." if ok else
                                "That code is wrong or expired. "
                                "Check your email and try again."},
                    200 if ok else 400)
            if self.path == "/auth/reset":
                email = (body.get("email", "") or "").strip().lower()
                if _rate_limited(f"reset:{email}", 5):
                    return self._send_json(
                        {"error": "Too many attempts. Try again later."}, 429)
                ok = auth_db.reset_with_otp(body.get("email", ""),
                                            body.get("code", ""),
                                            body.get("password", ""))
                return self._send_json(
                    {"ok": ok, "message": "Password updated — log in."
                     if ok else "That code is wrong or expired. Request a new code."},
                    200 if ok else 400)
            if self.path == "/auth/logout":
                auth_db.delete_session(
                    self._cookies().get(auth.SESSION_COOKIE))
                return self._send_json(
                    {"ok": True},
                    headers={"Set-Cookie": self._cookie_header(
                        auth.SESSION_COOKIE, "", 0)})
            if self.path.startswith("/api/"):
                user = self._require_user()
                if user is None:
                    return
                workspace = workspace_for(user["id"])
                with workspace.lock:
                    return self._api_post(body, user, workspace)
            self._send_json({"error": "not found"}, 404)
        except _TooLarge:
            self._send_json({"error": "Request too large."}, 413)
        except auth.AuthError as exc:
            self._send_json({"error": str(exc)}, exc.status)
        except RuntimeError as exc:
            self._send_json({"error": str(exc)}, 400)
        except Exception as exc:  # surface errors to the UI instead of crashing
            self._send_json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    def _api_post(self, body: dict, user: dict,
                  workspace: Workspace) -> None:
        assistant, store = workspace.assistant, workspace.store
        if (self.path.startswith("/api/admin/users/")
                and self.path.endswith("/block")):
            if not self._is_admin(user):
                return self._send_json({"error": "Admins only."}, 403)
            try:
                target_id = int(self.path[len("/api/admin/users/"):-len("/block")])
            except ValueError:
                return self._send_json({"error": "not found"}, 404)
            target = auth_db.get_user(target_id)
            if target is None:
                return self._send_json(
                    {"error": "User not found."}, 404)
            if target_id == user["id"] or self._is_admin(target):
                return self._send_json(
                    {"error": "You cannot block an admin account."}, 400)
            updated = auth_db.set_blocked(
                target_id, bool(body.get("blocked")))
            return self._send_json({"user": updated})
        elif self.path == "/api/upload":
            name = body.get("name", "notes.txt")
            # Every upload is processed in the background: the file is
            # accepted instantly and the UI polls until it is ready.
            job_id = uuid.uuid4().hex[:12]
            jobs[job_id] = {"status": "processing",
                            "user_id": user["id"], "name": name}
            threading.Thread(
                target=_run_upload_job,
                args=(job_id, user["id"], name, body),
                daemon=True).start()
            return self._send_json(
                {"job": job_id, "status": "processing",
                 "name": name, **workspace.stats()}, 202)
        elif self.path == "/api/sample":
            text = (ROOT / "data" / "sample_notes.md").read_text(encoding="utf-8")
            pages = [p.strip() for p in text.split("<!-- page -->") if p.strip()]
            doc = assistant.add_document("sample_notes.md", pages)
            workspace.persist_library()
            self._send_json({"added": doc.name, "pages": len(doc.pages),
                             "chunks": len(doc.chunks), **workspace.stats()})
        elif self.path == "/api/youtube":
            name, pages = ingest.youtube_transcript(body.get("url", ""))
            doc = assistant.add_document(name, pages)
            workspace.persist_library()
            self._send_json({"added": doc.name, "pages": len(doc.pages),
                             "chunks": len(doc.chunks), **workspace.stats()})
        elif self.path == "/api/ask":
            self._ask(body, workspace, stream=False)
        elif self.path == "/api/ask/stream":
            self._ask(body, workspace, stream=True)
        elif self.path == "/api/chats/new":
            chat = {"id": uuid.uuid4().hex[:12], "title": "New chat",
                    "messages": []}
            store.state.setdefault("chats", []).insert(0, chat)
            store.state["current_chat_id"] = chat["id"]
            store.state["history"] = []
            store.save()
            self._send_json({"chat": chat})
        elif self.path == "/api/chats/share":
            chat = _current_chat(store.state)
            if not chat or not chat.get("messages"):
                self._send_json(
                    {"error": "Ask something first, then share "
                              "the chat."}, 400)
                return
            user = self._current_user() or {}
            token = auth_db.create_shared_chat(
                user.get("id", 0), chat.get("title", "Shared chat"),
                chat["messages"])
            self._send_json({"token": token,
                             "path": f"/#/shared/{token}"})
        elif self.path == "/api/history/clear":
            store.state["history"] = []
            store.save()
            self._send_json({"history": []})
        elif self.path == "/api/flashcards/review":
            card = workspace.srs.review(body.get("card_id", ""),
                                        int(body.get("grade", 3)))
            store.state["srs"] = workspace.srs.state
            store.save()
            self._send_json({"card": card})
        elif self.path == "/api/quiz/result":
            workspace.progress.record(body.get("topic", "general"),
                                      bool(body.get("correct")))
            store.state["progress"] = workspace.progress.state
            store.save()
            self._send_json(workspace.progress.report())
        elif self.path == "/api/mock/submit":
            questions = body.get("questions", [])
            answers = body.get("answers", [])
            report = study.score_mock(questions, answers)
            for result in report["results"]:
                workspace.progress.record(result["topic"], result["correct"])
            store.state["progress"] = workspace.progress.state
            store.save()
            self._send_json({**report,
                             "progress": workspace.progress.report()})
        elif self.path == "/api/remove":
            removed = assistant.remove_document(body.get("id", ""))
            if removed:
                workspace.persist_library()
            self._send_json({"removed": removed, **workspace.stats()})
        else:
            self._send_json({"error": "not found"}, 404)

    def _ask(self, body: dict, workspace: Workspace, stream: bool) -> None:
        question = (body.get("question") or "").strip()
        if not question:
            return self._send_json({"error": "Ask a question first."}, 400)
        history = body.get("history")
        if history is None:
            history = workspace.store.state["history"]
        if stream:
            return self._ask_stream(body, workspace, question, history)
        result = workspace.assistant.ask(question, history=history, user_name=(self._current_user() or {}).get('name',''),
                                       user_profile=self._current_user(),
                                       user_memory=_memory_context(workspace),
            mode=body.get("mode", "standard"),
            lang=body.get("lang", "original"),
            source_id=body.get("source_id") or None)
        _save_turn(workspace, question, result["answer"])
        return self._send_json(result)

    def _ask_stream(self, body, workspace, question, history) -> None:
        # Server-sent events while the answer is being generated:
        # token events as words arrive, then done with citations.
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        def send(event: str, payload: dict) -> None:
            self.wfile.write(
                f"event: {event}\ndata: {json.dumps(payload)}\n\n".encode())
            self.wfile.flush()

        streamed = []
        def on_token(text):
            streamed.append(text)
            send("token", {"text": text})
        try:
            result = workspace.assistant.ask(question, history=history, user_name=(self._current_user() or {}).get('name',''),
                                       user_profile=self._current_user(),
                                       user_memory=_memory_context(workspace),
                mode=body.get("mode", "standard"),
                lang=body.get("lang", "original"),
                source_id=body.get("source_id") or None,
                on_token=on_token)
            if not streamed:
                # Non-streaming path (extractive/translated): still
                # reveal word by word so it feels alive.
                words = result["answer"].split(" ")
                for i in range(0, len(words), 3):
                    send("token", {"text": " ".join(words[i:i + 3]) + " "})
                    time.sleep(0.015)
            _save_turn(workspace, question, result["answer"])
            send("done", {"citations": result["citations"],
                          "confidence": result.get("confidence"),
                          "image": result.get("image"),
                          "answer": result["answer"]})
        except (BrokenPipeError, ConnectionResetError):
            pass  # client went away mid-stream


def create_server(port: int) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("0.0.0.0", port), Handler)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    print(f"AI Study Assistant running at http://localhost:{port}")
    llm = any(os.environ.get(key) for key in
              ("OPENAI_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY",
               "XAI_API_KEY"))
    print("LLM answers:", "on" if llm else "off (extractive mode)")
    print("Google sign-in:", "on" if auth.google_enabled()
          else "off (set GOOGLE_CLIENT_ID / GOOGLE_CLIENT_SECRET)")
    create_server(port).serve_forever()
