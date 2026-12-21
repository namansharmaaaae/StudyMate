"""Extra ingestion: DOCX, PPTX, OCR (images + scanned PDFs) and YouTube.

DOCX/PPTX are zip archives of XML, so they are parsed with the standard
library only — no python-docx needed. OCR and YouTube captions use
optional packages when installed and fail with a clear, actionable error
when they are not.
"""
from __future__ import annotations

import io
import json
import re
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"


def extract_docx_pages(data: bytes) -> list[str]:
    """Paragraphs from word/document.xml; page breaks split pages."""
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        root = ET.fromstring(archive.read("word/document.xml"))
    pages: list[list[str]] = [[]]
    for paragraph in root.iter(f"{W}p"):
        text = "".join(node.text or "" for node in paragraph.iter(f"{W}t"))
        if text.strip():
            pages[-1].append(text.strip())
        # Explicit page breaks (w:br w:type="page" or w:lastRenderedPageBreak)
        for br in paragraph.iter(f"{W}br"):
            if br.get(f"{W}type") == "page":
                pages.append([])
        if paragraph.find(f".//{W}lastRenderedPageBreak") is not None:
            pages.append([])
    return ["\n".join(page) for page in pages if page] or [""]


def extract_pptx_pages(data: bytes) -> list[str]:
    """One page per slide, text in slide order."""
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        slide_names = sorted(
            (n for n in archive.namelist()
             if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)),
            key=lambda n: int(re.search(r"(\d+)", n).group(1)))
        pages = []
        for name in slide_names:
            root = ET.fromstring(archive.read(name))
            texts = [node.text.strip() for node in root.iter(f"{A}t")
                     if node.text and node.text.strip()]
            pages.append(". ".join(texts))
    return pages or [""]


def ocr_image(data: bytes) -> str:
    """OCR a photo/scan of notes (needs Pillow + pytesseract + tesseract)."""
    try:
        import pytesseract
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "OCR needs extra packages: run `py -m pip install pytesseract "
            "Pillow` and install the Tesseract OCR program, then try again."
        ) from exc
    return _ocr(pytesseract, Image.open(io.BytesIO(data)))


def ocr_pdf_pages(data: bytes) -> list[str]:
    """OCR fallback for scanned PDFs with no embedded text layer."""
    try:
        import pytesseract
        from pdf2image import convert_from_bytes
    except ImportError as exc:
        raise RuntimeError(
            "That PDF looks scanned (no text layer). OCR needs: "
            "`py -m pip install pytesseract pdf2image Pillow` plus the "
            "Tesseract and Poppler programs installed."
        ) from exc
    # Render + OCR a few pages at a time: holding every page image of
    # a 30-page scan in RAM at once blew Render free tier's 512 MB.
    # Pages OCR in parallel within a batch (tesseract is a subprocess,
    # so threads genuinely help even under the GIL).
    import os
    from concurrent.futures import ThreadPoolExecutor
    workers = max(1, int(os.environ.get("STUDY_MATE_OCR_WORKERS", "4")))
    pages: list[str] = []
    page_no = 1
    while True:
        images = convert_from_bytes(
            data, dpi=150, first_page=page_no,
            last_page=page_no + workers - 1)
        if not images:
            break
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pages.extend(pool.map(lambda im: _ocr(pytesseract, im), images))
        if len(images) < workers:
            break
        page_no += workers
    return pages


def _ocr(pytesseract, image) -> str:
    """English OCR first (fast); Hindi retry only if English found
    almost nothing, which usually means a Devanagari scan."""
    config = "--oem 1 --psm 6"
    try:
        text = pytesseract.image_to_string(image, lang="eng", config=config)
    except Exception:
        text = pytesseract.image_to_string(image)
    if len(text.strip()) < 20:
        try:
            hindi = pytesseract.image_to_string(
                image, lang="hin", config=config)
            if len(hindi.strip()) > len(text.strip()):
                return hindi
        except Exception:
            pass
    return text


# -- YouTube -------------------------------------------------------------------

_VIDEO_ID_RE = re.compile(
    r"(?:youtube\.com/(?:watch\?[^#]*v=|shorts/|embed/|live/)|youtu\.be/)"
    r"([A-Za-z0-9_-]{11})")


def youtube_video_id(url: str) -> str | None:
    match = _VIDEO_ID_RE.search(url or "")
    if match:
        return match.group(1)
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", (url or "").strip()):
        return url.strip()
    return None


def _fetch(url: str) -> bytes:
    request = urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0 (StudyMate)"})
    with urllib.request.urlopen(request, timeout=20) as response:
        return response.read()


def _transcript_via_package(video_id: str) -> str | None:
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except ImportError:
        return None
    api = YouTubeTranscriptApi()
    # 1) Any available caption track, in any language (manual tracks
    #    first, English first) — lectures are often captioned in Hindi
    #    or another language rather than English.
    try:
        tracks = list(api.list(video_id))
        tracks.sort(key=lambda t: (t.is_generated,
                                   not t.language_code.startswith("en")))
        for track in tracks:
            try:
                fetched = track.fetch()
                text = " ".join(snippet.text for snippet in fetched)
                if text.strip():
                    return text
            except Exception:
                continue
            if getattr(track, "is_translatable", False):
                try:
                    fetched = track.translate("en").fetch()
                    text = " ".join(snippet.text for snippet in fetched)
                    if text.strip():
                        return text
                except Exception:
                    continue
    except Exception:
        pass
    # 2) Direct fetch with a broad language preference list.
    for languages in (["en", "en-IN", "hi", "hi-IN"], None):
        try:
            fetched = (api.fetch(video_id, languages=languages)
                       if languages else api.fetch(video_id))
            text = " ".join(snippet.text for snippet in fetched)
            if text.strip():
                return text
        except Exception:
            continue
    try:  # older package versions
        parts = YouTubeTranscriptApi.get_transcript(
            video_id, languages=["en", "en-IN", "hi", "hi-IN"])
        return " ".join(part["text"] for part in parts)
    except Exception:
        return None


def _transcript_via_captions(video_id: str) -> str | None:
    """Stdlib fallback: read captionTracks from the watch page, fetch the
    timed-text XML and flatten it."""
    try:
        html = _fetch(f"https://www.youtube.com/watch?v={video_id}").decode(
            "utf-8", "ignore")
        match = re.search(r'"captionTracks":(\[.*?\])', html)
        if not match:
            return None
        tracks = json.loads(match.group(1))
        if not tracks:
            return None
        # Prefer English, then any track.
        track = next((t for t in tracks
                      if t.get("languageCode", "").startswith("en")), tracks[0])
        xml = _fetch(track["baseUrl"].replace("\\u0026", "&")).decode(
            "utf-8", "ignore")
        root = ET.fromstring(xml)
        texts = [(node.text or "").strip() for node in root.iter("text")]
        return " ".join(t for t in texts if t)
    except Exception:
        return None


def youtube_transcript(url: str) -> tuple[str, list[str]]:
    """Return (document name, pages) for a lecture video's transcript.

    The transcript is split into ~5-minute-ish pages so citations still
    point somewhere meaningful.
    """
    video_id = youtube_video_id(url)
    if not video_id:
        raise RuntimeError("That doesn't look like a YouTube link.")
    text = _transcript_via_package(video_id) or _transcript_via_captions(video_id)
    if not text or not text.strip():
        raise RuntimeError(
            "No captions found for that video in any language — captions "
            "may be disabled, or YouTube is blocking caption requests from "
            "this network. Try a video with subtitles (check the CC button "
            "on YouTube), or download the transcript and upload it as a "
            ".txt file instead.")
    words = text.split()
    pages = [" ".join(words[i:i + 700]) for i in range(0, len(words), 700)]
    return f"youtube-{video_id}.txt", pages
