"""AI Study Assistant — web server (Python standard library only).

Run:  python3 app.py            ->  http://localhost:8000
PDF support:  pip install pypdf
Semantic embeddings + FAISS:  pip install -r requirements-embeddings.txt
Set OPENAI_API_KEY to switch from extractive answers to LLM-generated ones.
"""
from __future__ import annotations

import base64
import io
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from rag import StudyAssistant

ROOT = Path(__file__).parent
assistant = StudyAssistant()


def extract_pdf_pages(data: bytes) -> list[str]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError(
            "PDF support needs the pypdf package: run `pip install pypdf`, "
            "or upload .txt/.md notes instead."
        ) from exc
    reader = PdfReader(io.BytesIO(data))
    return [(page.extract_text() or "") for page in reader.pages]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # keep the console clean
        pass

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(length) or b"{}")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            html = (ROOT / "static" / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
        elif self.path == "/api/stats":
            self._send_json(assistant.stats())
        elif self.path == "/api/summary":
            self._send_json(assistant.summary())
        elif self.path == "/api/flashcards":
            self._send_json({"cards": assistant.flashcards()})
        elif self.path == "/api/quiz":
            self._send_json({"questions": assistant.quiz()})
        else:
            self._send_json({"error": "not found"}, 404)

    def do_POST(self):
        try:
            body = self._read_json()
            if self.path == "/api/upload":
                name = body.get("name", "notes.txt")
                if name.lower().endswith(".pdf"):
                    pages = extract_pdf_pages(base64.b64decode(body["data_base64"]))
                else:
                    pages = [body.get("text", "")]
                if not any(p.strip() for p in pages):
                    return self._send_json({"error": "No readable text found in that file."}, 400)
                doc = assistant.add_document(name, pages)
                self._send_json({"added": doc.name, "pages": len(doc.pages),
                                 "chunks": len(doc.chunks), **assistant.stats()})
            elif self.path == "/api/sample":
                text = (ROOT / "data" / "sample_notes.md").read_text(encoding="utf-8")
                # Split the sample on page markers so citations show pages.
                pages = [p.strip() for p in text.split("<!-- page -->") if p.strip()]
                doc = assistant.add_document("sample_notes.md", pages)
                self._send_json({"added": doc.name, "pages": len(doc.pages),
                                 "chunks": len(doc.chunks), **assistant.stats()})
            elif self.path == "/api/ask":
                question = (body.get("question") or "").strip()
                if not question:
                    return self._send_json({"error": "Ask a question first."}, 400)
                self._send_json(assistant.ask(question))
            elif self.path == "/api/remove":
                removed = assistant.remove_document(body.get("id", ""))
                self._send_json({"removed": removed, **assistant.stats()})
            else:
                self._send_json({"error": "not found"}, 404)
        except RuntimeError as exc:
            self._send_json({"error": str(exc)}, 400)
        except Exception as exc:  # surface errors to the UI instead of crashing
            self._send_json({"error": f"{type(exc).__name__}: {exc}"}, 500)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    print(f"AI Study Assistant running at http://localhost:{port}")
    print("LLM answers:", "on" if os.environ.get("OPENAI_API_KEY") else "off (extractive mode)")
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
