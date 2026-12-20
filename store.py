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
    def __init__(self, directory: str | None = None):
        self.dir = Path(directory or os.environ.get(
            "STUDY_MATE_DATA_DIR", "studymate_data"))
        self.path = self.dir / "state.json"
        self._lock = threading.Lock()
        self.state = {
            "documents": [],   # [{name, pages}]
            "history": [],     # [{role, content}]
            "srs": {},         # card_id -> SM-2 schedule
            "progress": {},    # topic -> {attempts, correct}
        }
        self.load()

    def load(self) -> None:
        try:
            saved = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                self.state.update({k: saved[k] for k in self.state if k in saved})
        except Exception:
            pass  # missing/corrupt state file -> start fresh

    def save(self) -> None:
        with self._lock:
            self.dir.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self.state), encoding="utf-8")
            tmp.replace(self.path)
