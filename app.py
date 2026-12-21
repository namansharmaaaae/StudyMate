"""AI Study Assistant — web server (Python standard library only).

Run:  python3 app.py            ->  http://localhost:8000
      py app.py                 (Windows)

Features: hybrid retrieval (TF-IDF + embeddings/FAISS) with cross-encoder
re-ranking, cited answers with confidence, chat history with follow-up
question rewriting, answer modes (standard / ELI5 / exam / one-liner),
streaming answers, summary, flashcards with SM-2 spaced repetition,
quiz with weak-topic tracking, timed mock tests, exports (Anki/Markdown),
PDF/DOCX/PPTX/TXT/MD uploads, OCR for scanned material, YouTube lecture
transcripts, and a persistent library that survives restarts.

Optional packages:
  pip install -r requirements-embeddings.txt   # FAISS + embeddings (+pypdf)
  pip install pytesseract pdf2image Pillow     # OCR (+ tesseract/poppler)
  pip install youtube-transcript-api           # YouTube captions
Set OPENAI_API_KEY to switch from extractive answers to LLM-generated ones.
"""
from __future__ import annotations

import base64
import io
import json
import os
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import ingest
import study
from rag import StudyAssistant
from store import Store

ROOT = Path(__file__).parent
assistant = StudyAssistant()
store = Store()
srs = study.SpacedRepetition(store.state["srs"])
progress = study.ProgressTracker(store.state["progress"])


def _restore_library() -> None:
    for saved in store.state["documents"]:
        assistant.add_document(saved["name"], saved["pages"])


def _persist_library() -> None:
    store.state["documents"] = [
        {"name": d.name, "pages": d.pages} for d in assistant.documents.values()]
    store.save()


_restore_library()

# Background jobs for slow ingestion (scanned-PDF OCR). A 15-page scan
# can take minutes on a free-tier CPU — far past any proxy timeout —
# so the upload returns immediately and the UI polls for completion.
jobs: dict[str, dict] = {}


def _run_ocr_job(job_id: str, name: str, data: bytes) -> None:
    try:
        pages = ingest.ocr_pdf_pages(data)
        if not any(p.strip() for p in pages):
            raise RuntimeError("OCR found no readable text in that PDF.")
        doc = assistant.add_document(name, pages)
        _persist_library()
        jobs[job_id] = {"status": "done", "added": doc.name,
                        "pages": len(doc.pages), "chunks": len(doc.chunks)}
    except Exception as exc:
        jobs[job_id] = {"status": "error", "error": str(exc)}


def pdf_text_pages(data: bytes) -> list[str] | None:
    """Text-layer pages, or None if the PDF is scanned (needs OCR)."""
    try:
        from pypdf import PdfReader
    except ImportError:
        return None
    reader = PdfReader(io.BytesIO(data))
    pages = [(page.extract_text() or "") for page in reader.pages]
    return pages if any(p.strip() for p in pages) else None


def extract_pdf_pages(data: bytes) -> list[str]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError(
            "PDF support needs the pypdf package: run `py -m pip install pypdf` on Windows (or `python3 -m pip install pypdf`), "
            "or upload .txt/.md notes instead."
        ) from exc
    reader = PdfReader(io.BytesIO(data))
    pages = [(page.extract_text() or "") for page in reader.pages]
    if not any(page.strip() for page in pages):
        # Scanned PDF with no text layer -> OCR fallback.
        pages = ingest.ocr_pdf_pages(data)
    return pages


def extract_upload(name: str, body: dict) -> list[str]:
    lower = name.lower()
    if lower.endswith((".txt", ".md")) and "text" in body:
        return [body.get("text", "")]
    data = base64.b64decode(body["data_base64"])
    if lower.endswith(".pdf"):
        return extract_pdf_pages(data)
    if lower.endswith(".docx"):
        return ingest.extract_docx_pages(data)
    if lower.endswith(".pptx"):
        return ingest.extract_pptx_pages(data)
    if lower.endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp")):
        return [ingest.ocr_image(data)]
    return [data.decode("utf-8", "ignore")]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # keep the console clean
        pass

    # -- helpers -------------------------------------------------------------
    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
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

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(length) or b"{}")

    def _stats(self) -> dict:
        return {**assistant.stats(),
                "history_length": len(store.state["history"]),
                "progress": progress.report()}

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
            elif path == "/api/stats":
                self._send_json(self._stats())
            elif path == "/api/job":
                job = jobs.get(query.get("id", [""])[0])
                if job is None:
                    self._send_json({"error": "unknown job"}, 404)
                elif job["status"] == "done":
                    self._send_json({**job, **self._stats()})
                else:
                    self._send_json(job)
            elif path == "/api/summary":
                self._send_json(assistant.summary(
                    lang=query.get("lang", ["original"])[0],
                    source_id=query.get("source", [None])[0] or None))
            elif path == "/api/languages":
                import translate as tr
                self._send_json({"languages": tr.LANGUAGES})
            elif path == "/api/flashcards":
                cards = srs.annotate(assistant.flashcards(count=20))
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
            elif path == "/api/progress":
                self._send_json(progress.report())
            elif path == "/api/export":
                self._export(query)
            else:
                self._send_json({"error": "not found"}, 404)
        except Exception as exc:
            self._send_json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    def _export(self, query: dict) -> None:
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
            if self.path == "/api/upload":
                name = body.get("name", "notes.txt")
                if name.lower().endswith(".pdf") and "data_base64" in body:
                    data = base64.b64decode(body["data_base64"])
                    if pdf_text_pages(data) is None:
                        # Scanned PDF: OCR in the background, poll /api/job.
                        job_id = uuid.uuid4().hex[:12]
                        jobs[job_id] = {"status": "processing",
                                        "name": name}
                        threading.Thread(
                            target=_run_ocr_job,
                            args=(job_id, name, data), daemon=True).start()
                        return self._send_json(
                            {"job": job_id, "status": "processing",
                             "name": name, **self._stats()}, 202)
                pages = extract_upload(name, body)
                if not any(p.strip() for p in pages):
                    return self._send_json(
                        {"error": "No readable text found in that file."}, 400)
                doc = assistant.add_document(name, pages)
                _persist_library()
                self._send_json({"added": doc.name, "pages": len(doc.pages),
                                 "chunks": len(doc.chunks), **self._stats()})
            elif self.path == "/api/sample":
                text = (ROOT / "data" / "sample_notes.md").read_text(encoding="utf-8")
                pages = [p.strip() for p in text.split("<!-- page -->") if p.strip()]
                doc = assistant.add_document("sample_notes.md", pages)
                _persist_library()
                self._send_json({"added": doc.name, "pages": len(doc.pages),
                                 "chunks": len(doc.chunks), **self._stats()})
            elif self.path == "/api/youtube":
                name, pages = ingest.youtube_transcript(body.get("url", ""))
                doc = assistant.add_document(name, pages)
                _persist_library()
                self._send_json({"added": doc.name, "pages": len(doc.pages),
                                 "chunks": len(doc.chunks), **self._stats()})
            elif self.path == "/api/ask":
                self._ask(body, stream=False)
            elif self.path == "/api/ask/stream":
                self._ask(body, stream=True)
            elif self.path == "/api/history/clear":
                store.state["history"] = []
                store.save()
                self._send_json({"history": []})
            elif self.path == "/api/flashcards/review":
                card = srs.review(body.get("card_id", ""),
                                  int(body.get("grade", 3)))
                store.state["srs"] = srs.state
                store.save()
                self._send_json({"card": card})
            elif self.path == "/api/quiz/result":
                progress.record(body.get("topic", "general"),
                                bool(body.get("correct")))
                store.state["progress"] = progress.state
                store.save()
                self._send_json(progress.report())
            elif self.path == "/api/mock/submit":
                questions = body.get("questions", [])
                answers = body.get("answers", [])
                report = study.score_mock(questions, answers)
                for result in report["results"]:
                    progress.record(result["topic"], result["correct"])
                store.state["progress"] = progress.state
                store.save()
                self._send_json({**report, "progress": progress.report()})
            elif self.path == "/api/remove":
                removed = assistant.remove_document(body.get("id", ""))
                if removed:
                    _persist_library()
                self._send_json({"removed": removed, **self._stats()})
            else:
                self._send_json({"error": "not found"}, 404)
        except RuntimeError as exc:
            self._send_json({"error": str(exc)}, 400)
        except Exception as exc:  # surface errors to the UI instead of crashing
            self._send_json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    def _ask(self, body: dict, stream: bool) -> None:
        question = (body.get("question") or "").strip()
        if not question:
            return self._send_json({"error": "Ask a question first."}, 400)
        history = body.get("history")
        if history is None:
            history = store.state["history"]
        result = assistant.ask(question, history=history,
                               mode=body.get("mode", "standard"),
                               lang=body.get("lang", "original"),
                               source_id=body.get("source_id") or None)
        store.state["history"] = (store.state["history"] + [
            {"role": "user", "content": question},
            {"role": "assistant", "content": result["answer"]},
        ])[-40:]
        store.save()
        if not stream:
            return self._send_json(result)
        # Server-sent events: meta first, then the answer in word chunks,
        # then a done event with citations/confidence.
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        def send(event: str, payload: dict) -> None:
            self.wfile.write(
                f"event: {event}\ndata: {json.dumps(payload)}\n\n".encode())
            self.wfile.flush()

        try:
            self._stream_events(send, result)
        except (BrokenPipeError, ConnectionResetError):
            pass  # client went away mid-stream

    def _stream_events(self, send, result) -> None:
        send("meta", {"mode": result["mode"],
                      "confidence": result.get("confidence"),
                      "rewritten_query": result.get("rewritten_query")})
        words = result["answer"].split(" ")
        for i in range(0, len(words), 4):
            send("token", {"text": " ".join(words[i:i + 4]) + " "})
            time.sleep(0.02)
        send("done", {"citations": result["citations"],
                      "confidence": result.get("confidence"),
                      "answer": result["answer"]})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    print(f"AI Study Assistant running at http://localhost:{port}")
    print("LLM answers:", "on" if os.environ.get("OPENAI_API_KEY") else "off (extractive mode)")
    print(f"Library restored: {len(assistant.documents)} document(s)")
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
