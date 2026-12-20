"""Study-effectiveness features: spaced repetition (SM-2), weak-topic
tracking, mock-test scoring and export formats.

All state is plain JSON-serialisable dicts so the server can persist it
next to the document library.
"""
from __future__ import annotations

import hashlib
import time

DAY = 24 * 60 * 60


def card_id(front: str) -> str:
    return hashlib.sha1(front.encode("utf-8")).hexdigest()[:12]


class SpacedRepetition:
    """SM-2 scheduling (the algorithm behind Anki's classic scheduler).

    Each card carries: repetitions, interval_days, ease factor, due time.
    Grades are 0-5; below 3 the card resets to a 1-day interval.
    """

    def __init__(self, state: dict | None = None):
        self.state: dict[str, dict] = state or {}

    def review(self, cid: str, grade: int, now: float | None = None) -> dict:
        now = time.time() if now is None else now
        grade = max(0, min(5, int(grade)))
        card = self.state.get(cid, {
            "repetitions": 0, "interval_days": 0, "ease": 2.5, "due": now,
            "reviews": 0, "lapses": 0,
        })
        if grade < 3:
            card["repetitions"] = 0
            card["interval_days"] = 1
            card["lapses"] = card.get("lapses", 0) + 1
        else:
            if card["repetitions"] == 0:
                card["interval_days"] = 1
            elif card["repetitions"] == 1:
                card["interval_days"] = 6
            else:
                card["interval_days"] = round(
                    card["interval_days"] * card["ease"])
            card["repetitions"] += 1
        card["ease"] = max(1.3, card["ease"] + (
            0.1 - (5 - grade) * (0.08 + (5 - grade) * 0.02)))
        card["due"] = now + card["interval_days"] * DAY
        card["reviews"] = card.get("reviews", 0) + 1
        card["last_grade"] = grade
        self.state[cid] = card
        return card

    def annotate(self, cards: list[dict], now: float | None = None) -> list[dict]:
        """Attach scheduling info; due (and new) cards first."""
        now = time.time() if now is None else now
        annotated = []
        for card in cards:
            cid = card.get("id") or card_id(card["front"])
            sched = self.state.get(cid)
            annotated.append({
                **card, "id": cid,
                "due": bool(sched is None or sched["due"] <= now),
                "interval_days": sched["interval_days"] if sched else 0,
                "repetitions": sched["repetitions"] if sched else 0,
            })
        annotated.sort(key=lambda c: (not c["due"], c["interval_days"]))
        return annotated


class ProgressTracker:
    """Per-topic quiz performance, so weak topics can be surfaced."""

    def __init__(self, state: dict | None = None):
        self.state: dict[str, dict] = state or {}

    def record(self, topic: str, correct: bool) -> dict:
        topic = (topic or "general").strip().lower()
        entry = self.state.setdefault(topic, {"attempts": 0, "correct": 0})
        entry["attempts"] += 1
        entry["correct"] += 1 if correct else 0
        return entry

    def report(self) -> dict:
        topics = []
        for topic, e in self.state.items():
            accuracy = e["correct"] / e["attempts"] if e["attempts"] else 0.0
            topics.append({"topic": topic, "attempts": e["attempts"],
                           "correct": e["correct"],
                           "accuracy": round(accuracy, 3)})
        topics.sort(key=lambda t: (t["accuracy"], -t["attempts"]))
        weak = [t for t in topics if t["attempts"] >= 2 and t["accuracy"] < 0.7]
        total_attempts = sum(t["attempts"] for t in topics)
        total_correct = sum(t["correct"] for t in topics)
        return {
            "topics": topics,
            "weak_topics": weak,
            "overall_accuracy": round(total_correct / total_attempts, 3)
            if total_attempts else None,
            "total_attempts": total_attempts,
        }


def score_mock(questions: list[dict], answers: list[str]) -> dict:
    """Grade a mock test and break the score down by topic."""
    results = []
    by_topic: dict[str, dict] = {}
    for question, given in zip(questions, answers):
        correct = given == question["answer"]
        topic = question.get("topic", "general")
        bucket = by_topic.setdefault(topic, {"attempts": 0, "correct": 0})
        bucket["attempts"] += 1
        bucket["correct"] += 1 if correct else 0
        results.append({"question": question["question"],
                        "your_answer": given, "answer": question["answer"],
                        "correct": correct, "topic": topic,
                        "source": question.get("source")})
    score = sum(1 for r in results if r["correct"])
    return {
        "score": score, "total": len(questions),
        "percentage": round(100 * score / len(questions), 1) if questions else 0,
        "results": results,
        "by_topic": [{"topic": t, **v} for t, v in sorted(by_topic.items())],
    }


# -- exports -----------------------------------------------------------------

def export_flashcards_anki(cards: list[dict]) -> str:
    """Tab-separated front/back — Anki imports this directly."""
    lines = ["#separator:tab", "#html:false"]
    for card in cards:
        front = card["front"].replace("\t", " ").replace("\n", " ")
        back = card["back"].replace("\t", " ").replace("\n", " ")
        lines.append(f"{front}\t{back}")
    return "\n".join(lines) + "\n"


def export_summary_markdown(summary: dict) -> str:
    lines = ["# StudyMate summary", ""]
    lines += [f"- {point}" for point in summary.get("points", [])]
    if summary.get("key_terms"):
        lines += ["", "## Key terms", "",
                  ", ".join(summary["key_terms"])]
    return "\n".join(lines) + "\n"


def export_quiz_markdown(questions: list[dict]) -> str:
    lines = ["# StudyMate quiz", ""]
    for i, q in enumerate(questions, start=1):
        lines.append(f"**{i}. {q['question']}**")
        for option in q["options"]:
            mark = " ✓" if option == q["answer"] else ""
            lines.append(f"- {option}{mark}")
        lines.append("")
    return "\n".join(lines)
