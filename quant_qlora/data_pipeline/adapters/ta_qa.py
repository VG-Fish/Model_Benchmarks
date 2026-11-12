"""Adapter (a): TA-written Q&A in JSONL or CSV.

Columns / keys (only question, answer, topic, author, reviewer are required):
    question, answer, reasoning, topic, difficulty, author, reviewer, license,
    key_verified, id, grading (a JSON object, or a JSON string in CSV), thinking

Rules: the reviewer must be a different person than the author (two-person review),
the topic must be one of schema.TOPICS, and the license defaults to "purdue-ta-authored".
Rejected rows come back with a reason; nothing is silently dropped.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from data_pipeline.schema import TOPICS, make_record, norm_topic

DEFAULT_LICENSE = "purdue-ta-authored"
_TRUE = {"1", "true", "yes", "y", "t"}


def _bool(v) -> bool:
    return v is True or str(v).strip().lower() in _TRUE


def _rows(path: Path):
    if path.suffix.lower() == ".csv":
        with open(path, newline="", encoding="utf-8") as f:
            for i, row in enumerate(csv.DictReader(f), start=2):
                yield f"{path.name}:{i}", {k.strip(): (v or "").strip() for k, v in row.items() if k}
    else:
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f, start=1):
                if line.strip():
                    yield f"{path.name}:{i}", json.loads(line)


def row_to_record(row: dict, where: str) -> tuple[dict | None, str | None]:
    q, a = str(row.get("question") or "").strip(), str(row.get("answer") or "").strip()
    if not q or not a:
        return None, "missing question or answer"
    topic = norm_topic(row.get("topic"))
    if topic not in TOPICS:
        return None, f"unknown topic {row.get('topic')!r}"
    author = str(row.get("author") or "").strip()
    reviewer = str(row.get("reviewer") or "").strip()
    if not author:
        return None, "missing author"
    if not reviewer:
        return None, "missing reviewer"
    if reviewer.lower() == author.lower():
        return None, "reviewer is the author"
    grading = row.get("grading") or None
    if isinstance(grading, str):
        try:
            grading = json.loads(grading)
        except json.JSONDecodeError:
            return None, "grading is not valid JSON"
    thinking = row.get("thinking")
    rec = make_record(
        q, a, topic=topic, source="ta_qa", license=row.get("license") or DEFAULT_LICENSE,
        producer=author, origin=where, reviewer=reviewer, key_verified=_bool(row.get("key_verified")),
        reasoning=row.get("reasoning") or None, grading=grading, difficulty=row.get("difficulty") or None,
        id=row.get("id") or None, created=row.get("created") or None,
        enable_thinking=None if thinking in (None, "") else _bool(thinking),
    )
    return rec, None


def load_ta_qa(path) -> tuple[list[dict], list[dict]]:
    path = Path(path)
    recs, rejects = [], []
    for where, row in _rows(path):
        rec, why = row_to_record(row, where)
        if rec is None:
            rejects.append({"origin": where, "source": "ta_qa", "reason": why})
        else:
            recs.append(rec)
    return recs, rejects
