"""Adapter (b): items derived from course material (lab manuals, lecture notes, prelabs).

Input is JSONL, one item per line, written by whoever turns a document section into Q&A:
    {"question", "answer", "topic", "doc", "section", "page", "author", "reviewer",
     "license", "key_verified", "difficulty", "reasoning", "grading", "id"}

origin is "{doc}#{section}" (plus "p{page}" when given) so every record points back to its
source passage. The license defaults to "purdue-course-permission-pending", which
should_train.py treats as disallowed until the course owner grants permission and the
tag is changed (e.g. to "purdue-course-permission-granted").
"""

from __future__ import annotations

import json
from pathlib import Path

from data_pipeline.schema import TOPICS, make_record, norm_topic

DEFAULT_LICENSE = "purdue-course-permission-pending"


def load_course_material(path) -> tuple[list[dict], list[dict]]:
    path = Path(path)
    recs, rejects = [], []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            if not line.strip():
                continue
            where = f"{path.name}:{i}"
            row = json.loads(line)
            q, a = str(row.get("question") or "").strip(), str(row.get("answer") or "").strip()
            doc = str(row.get("doc") or "").strip()
            topic = norm_topic(row.get("topic"))
            why = None
            if not q or not a:
                why = "missing question or answer"
            elif not doc:
                why = "missing doc (source document)"
            elif topic not in TOPICS:
                why = f"unknown topic {row.get('topic')!r}"
            if why:
                rejects.append({"origin": where, "source": "course_material", "reason": why})
                continue
            origin = f"{doc}#{row.get('section') or ''}"
            if row.get("page") not in (None, ""):
                origin += f"p{row['page']}"
            recs.append(make_record(
                q, a, topic=topic, source="course_material",
                license=row.get("license") or DEFAULT_LICENSE,
                producer=row.get("author") or "unknown", origin=origin,
                reviewer=row.get("reviewer") or None, key_verified=bool(row.get("key_verified")),
                reasoning=row.get("reasoning") or None, grading=row.get("grading") or None,
                difficulty=row.get("difficulty") or None, id=row.get("id") or None,
            ))
    return recs, rejects
