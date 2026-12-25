"""Persistent state for StudyMate: document library, chat history,
spaced-repetition schedule and quiz progress.

Everything lives in one JSON file under the data directory
(STUDY_MATE_DATA_DIR, default ./studymate_data) so the library survives
server restarts. Writes are atomic (temp file + rename).
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path


class Store:
    def __init__(self, directory: str | None = None, user_id: int | None = None):
        self.user_id = user_id
        self._db = None
        import db as dbmod
        if dbmod.database_url() and user_id is not None:
            self._db = dbmod.DB(Path(directory or ".") / "unused.db")
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS user_state ("
                "user_id INTEGER PRIMARY KEY, state JSONB NOT NULL)")
        self.dir = Path(directory or os.environ.get(
            "STUDY_MATE_DATA_DIR", "studymate_data"))
        self.path = self.dir / "state.json"
        self._lock = threading.Lock()
        self.state = {
            "documents": [],   # [{name, pages}]
            "history": [],     # [{role, content}]
            "srs": {},         # card_id -> SM-2 schedule
            "progress": {},    # topic -> {attempts, correct}
            "chats": [],       # [{id,title,messages:[{role,content}]}]
            "current_chat_id": None,
        }
        self.load()

    def load(self) -> None:
        if self._db is not None:
            rows = self._db.execute(
                "SELECT state FROM user_state WHERE user_id = ?",
                (self.user_id,))
            if rows:
                saved = rows[0]["state"]
                if isinstance(saved, str):
                    saved = json.loads(saved)
                self.state.update({k: saved[k] for k in self.state if k in saved})
            return
        try:
            saved = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                self.state.update({k: saved[k] for k in self.state if k in saved})
        except Exception:
            pass  # missing/corrupt state file -> start fresh

    def save(self) -> None:
        if self._db is not None:
            self._db.execute(
                "INSERT INTO user_state (user_id, state) VALUES (?, ?::jsonb)"
                " ON CONFLICT (user_id) DO UPDATE SET state = EXCLUDED.state",
                (self.user_id, json.dumps(self.state)))
            return
        with self._lock:
            self.dir.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self.state), encoding="utf-8")
            tmp.replace(self.path)
