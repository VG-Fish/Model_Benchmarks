"""Training-record schema shared by every pipeline stage.

A record is exactly what quant_qlora/qlora/chat_data.py consumes (id, messages,
chat_template_kwargs, level) plus metadata keys that chat_data ignores:

    {"id": "ta_qa-1a2b3c4d5e6f",
     "messages": [{"role": "system", "content": DEFAULT_SYSTEM},
                  {"role": "user", "content": "question"},
                  {"role": "assistant", "content": "answer", "reasoning_content": "optional"}],
     "chat_template_kwargs": {"enable_thinking": false},      # optional
     "level": "applied",                                       # difficulty, optional
     "topic": "rc_timing", "source": "ta_qa", "license": "purdue-ta-authored",
     "provenance": {"producer": "...", "origin": "...", "created": "...",
                    "reviewer": "...", "key_verified": true},
     "grading": {...}}                                         # optional, sweep/grade.py schema
"""

from __future__ import annotations

import hashlib
import re
from datetime import date

# The 12 categories of evals/ece2k7.md (6 items each in the v1 eval).
TOPICS = (
    "dc_measurement", "circuit_equivalents", "scope_waveforms", "scope_triggering",
    "capacitors_inductors", "rc_timing", "rl_transients", "passive_filters",
    "operational_amplifiers", "sensors_bridges", "diodes_rectifiers", "transformers_regulation",
)
SOURCE_KINDS = ("ta_qa", "course_material", "teacher")
DIFFICULTIES = ("foundational", "applied", "diagnostic")

# License tags that block training (should_train.py). Tags are compared after norm_license().
DEFAULT_DISALLOWED_LICENSES = frozenset({
    "unknown", "unlicensed", "proprietary",
    "student-data-no-consent",
    "purdue-course-permission-pending",
    "teacher-license-unverified",
})

# Identical to the system prompt of every evals/ece2k7.jsonl item, so training matches serving.
DEFAULT_SYSTEM = (
    "You are co_TA, a teaching assistant for undergraduate electrical and computer engineering "
    "(ECE) labs. Help students understand concepts, debug circuits and code, and prepare for lab. "
    "Guide rather than hand over answers: point to the relevant principle, ask what they have "
    "measured or tried, and suggest the next check. When a student shows their own work or asks "
    "you to check a calculation, say clearly whether it is right and give the correct value with "
    "units. Keep answers concise and focused on the student's question, and never compromise lab "
    "safety."
)

_TOPIC_ALIASES = {"op_amps": "operational_amplifiers", "opamps": "operational_amplifiers",
                  "filters": "passive_filters", "diodes": "diodes_rectifiers",
                  "transformers": "transformers_regulation", "oscilloscope": "scope_waveforms"}


def norm_license(s) -> str:
    return str(s or "").strip().lower().replace("_", "-").replace(" ", "-")


def norm_topic(s) -> str:
    t = re.sub(r"[\s\-/]+", "_", str(s or "").strip().lower())
    return _TOPIC_ALIASES.get(t, t)


def _sha(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def make_record(question: str, answer: str, *, topic: str, source: str, license: str,
                producer: str, origin: str, reviewer: str | None = None, key_verified: bool = False,
                reasoning: str | None = None, system: str | None = DEFAULT_SYSTEM,
                grading: dict | None = None, difficulty: str | None = None, id: str | None = None,
                created: str | None = None, enable_thinking: bool | None = None) -> dict:
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": question.strip()})
    a = {"role": "assistant", "content": answer.strip()}
    if reasoning and reasoning.strip():
        a["reasoning_content"] = reasoning.strip()
    msgs.append(a)
    rec = {
        "id": id or f"{source}-{_sha(question.strip())[:12]}",
        "messages": msgs,
        "topic": norm_topic(topic),
        "source": source,
        "license": norm_license(license),
        "provenance": {"producer": producer, "origin": origin,
                       "created": created or date.today().isoformat(),
                       "reviewer": reviewer, "key_verified": bool(key_verified)},
    }
    if enable_thinking is not None:
        rec["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}
    if difficulty:
        rec["level"] = difficulty
    if grading:
        rec["grading"] = grading
    return rec


def validate_record(rec: dict) -> list[str]:
    """Return a list of problems (empty when the record is usable)."""
    errs = []
    if not rec.get("id"):
        errs.append("missing id")
    msgs = rec.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return errs + ["no messages"]
    for m in msgs:
        if not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant"):
            errs.append("bad message role")
            break
        if not isinstance(m.get("content"), str):
            errs.append("non-string content")
            break
    if not any(m.get("role") == "user" for m in msgs if isinstance(m, dict)):
        errs.append("no user turn")
    last = msgs[-1] if isinstance(msgs[-1], dict) else {}
    if last.get("role") != "assistant" or not str(last.get("content") or "").strip():
        errs.append("last turn is not a non-empty assistant answer")
    if rec.get("topic") not in TOPICS:
        errs.append(f"unknown topic {rec.get('topic')!r}")
    if rec.get("source") not in SOURCE_KINDS:
        errs.append(f"unknown source {rec.get('source')!r}")
    if not norm_license(rec.get("license")):
        errs.append("missing license tag")
    prov = rec.get("provenance") or {}
    if not prov.get("producer") or not prov.get("origin"):
        errs.append("provenance needs producer and origin")
    return errs


def question_text(rec: dict) -> str:
    return "\n".join(m.get("content") or "" for m in rec.get("messages", []) if m.get("role") == "user")


def answer_text(rec: dict) -> str:
    parts = []
    for m in rec.get("messages", []):
        if m.get("role") == "assistant":
            parts.append(m.get("reasoning_content") or m.get("reasoning") or "")
            parts.append(m.get("content") or "")
    return "\n".join(p for p in parts if p)


def full_text(rec: dict) -> str:
    return question_text(rec) + "\n" + answer_text(rec)


def has_thinking(rec: dict) -> bool:
    return any(m.get("role") == "assistant" and str(m.get("reasoning_content") or m.get("reasoning") or "").strip()
               for m in rec.get("messages", []))
