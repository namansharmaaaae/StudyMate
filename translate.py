"""Translation for summaries and answers, with zero API keys.

Uses Google Translate's free public endpoint (the same one the
deep-translator package wraps) via the standard library only, so the
project keeps its zero-dependency promise. If the network or endpoint
is unavailable, callers get the original text back plus a flag saying
translation did not happen — never a silent fake.

Set STUDY_MATE_TRANSLATE=off to disable (fully offline mode).
"""
from __future__ import annotations

import json
import os
import re
import urllib.parse
import urllib.request

# code -> display name, shown in the UI language picker
LANGUAGES = {
    "original": "Original language",
    "en": "English",
    "hi": "Hindi (हिन्दी)",
    "hinglish": "Hinglish (Hindi in Roman script)",
    "bn": "Bengali (বাংলা)",
    "ta": "Tamil (தமிழ்)",
    "te": "Telugu (తెలుగు)",
    "mr": "Marathi (मराठी)",
    "gu": "Gujarati (ગુજરાતી)",
    "pa": "Punjabi (ਪੰਜਾਬੀ)",
    "kn": "Kannada (ಕನ್ನಡ)",
    "ml": "Malayalam (മലയാളം)",
    "ur": "Urdu (اردو)",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
}

_cache: dict[tuple[str, str], str] = {}

# Devanagari -> Roman transliteration table for Hinglish output.
# Approximate and readable rather than scholarly: "पढ़ाई" -> "padhai".
_DEVANAGARI = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo",
    "ऋ": "ri", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au",
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "ny",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh", "ष": "sh",
    "स": "s", "ह": "h", "क्ष": "ksh", "त्र": "tr", "ज्ञ": "gy",
    "ा": "aa", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo", "ृ": "ri",
    "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ं": "n", "ँ": "n",
    "ः": "h", "़": "", "्": "", "।": ".", "॥": ".",
}
_CONSONANTS = set("कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसह")


def to_hinglish(text: str) -> str:
    """Transliterate Devanagari Hindi into Roman script (Hinglish)."""
    out, i = [], 0
    while i < len(text):
        pair = text[i:i + 2]
        if pair in ("क्ष", "त्र", "ज्ञ"):
            out.append(_DEVANAGARI[pair]); i += 2; continue
        ch = text[i]
        if ch in _CONSONANTS:
            nxt = text[i + 1] if i + 1 < len(text) else ""
            out.append(_DEVANAGARI[ch])
            # inherent "a" unless a matra/halant follows
            if nxt not in "ािीुूृेैोौ्ंँः":
                out.append("a")
        elif ch in _DEVANAGARI:
            out.append(_DEVANAGARI[ch])
        else:
            out.append(ch)
        i += 1
    roman = "".join(out)
    # tidy common schwa endings: "padhaai" is fine, "kitaaba" -> "kitaab"
    roman = re.sub(r"([bcdfghjklmnpqrstvwxyz])a(\s|$|[.,!?])", r"\1\2", roman)
    return roman


def detect_script(text: str) -> str:
    """Rough source-language guess from script, for 'already in target'."""
    for ch in text:
        if "ऀ" <= ch <= "ॿ":
            return "hi"
        if "ঀ" <= ch <= "৿":
            return "bn"
        if "஀" <= ch <= "௿":
            return "ta"
        if "ఀ" <= ch <= "౿":
            return "te"
        if "؀" <= ch <= "ۿ":
            return "ur"
    return "en"


def _google_translate(text: str, target: str) -> str:
    params = urllib.parse.urlencode(
        {"client": "gtx", "sl": "auto", "tl": target, "dt": "t", "q": text})
    req = urllib.request.Request(
        "https://translate.googleapis.com/translate_a/single?" + params,
        headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return "".join(part[0] for part in data[0] if part and part[0])


def translate(text: str, target: str) -> tuple[str, bool]:
    """Translate text into target language.

    Returns (text, translated?). On any failure, or when the text is
    already in the target language, returns the original unchanged.
    """
    if not text or not text.strip():
        return text, False
    if target in (None, "", "original"):
        return text, False
    if os.environ.get("STUDY_MATE_TRANSLATE", "").lower() == "off":
        return text, False
    if target == "hinglish":
        hindi, done = translate(text, "hi")
        return to_hinglish(hindi), done or detect_script(text) == "hi"
    if target not in LANGUAGES:
        return text, False
    if detect_script(text) == target:
        return text, False  # already in that language
    key = (text, target)
    if key in _cache:
        return _cache[key], True
    try:
        # endpoint accepts long q, but chunk to stay safe
        chunks = [text[i:i + 1800] for i in range(0, len(text), 1800)]
        result = " ".join(_google_translate(c, target) for c in chunks)
    except Exception:
        return text, False
    if result.strip():
        _cache[key] = result
        return result, True
    return text, False


def translate_many(texts: list[str], target: str) -> tuple[list[str], bool]:
    """Translate a list (summary points, key terms) in one request."""
    if not texts or target in (None, "", "original"):
        return texts, False
    joined, done = translate("\n".join(texts), target)
    parts = [p.strip() for p in joined.split("\n")]
    if done and len(parts) == len(texts):
        return parts, True
    # fall back to per-item translation
    out, any_done = [], False
    for t in texts:
        translated, ok = translate(t, target)
        out.append(translated)
        any_done = any_done or ok
    return out, any_done
