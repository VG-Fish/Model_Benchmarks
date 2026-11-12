"""Adapter (c): teacher-generated answers from the current pick model.

The teacher is served behind an OpenAI-compatible endpoint whose location comes from the
environment, never from code or logs:

    TEACHER_BASE_URL   e.g. the vLLM server of the current pick (with or without /v1)
    TEACHER_MODEL      served model name
    TEACHER_API_KEY    optional bearer token

Seeds are questions WITH a verified key and a rule grading spec (sweep/grade.py schema:
exact / numeric / rubric). The teacher answers each seed; the answer is graded with the
repo's own grader and kept only when the grader marks the final answer correct
(detail.pass is True). Seeds without a verified key or with judge-only grading are
rejected up front, because a correct-looking answer with an unverified key is not evidence
of correctness.

Teacher records get license "teacher-license-unverified" by default, which should_train.py
blocks: the pick model's license terms for training on its outputs have not been checked.
Change --license-tag only after someone has read the model card and license.

    python -m data_pipeline.adapters.teacher --seeds seeds.jsonl --out teacher.jsonl
(run from quant_qlora/). Nothing about the endpoint is printed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

from data_pipeline.schema import DEFAULT_SYSTEM, TOPICS, make_record, norm_topic

DEFAULT_LICENSE = "teacher-license-unverified"
RULE_TYPES = ("exact", "numeric", "rubric")
REPO_ROOT = Path(__file__).resolve().parents[3]


class OpenAIClient:
    """Minimal chat-completions client. Reads config from env; never prints it."""

    def __init__(self, base_url: str | None = None, model: str | None = None,
                 api_key: str | None = None, timeout: float = 600.0):
        self.base = (base_url or os.environ.get("TEACHER_BASE_URL") or "").rstrip("/")
        self.model = model or os.environ.get("TEACHER_MODEL") or ""
        self.key = api_key if api_key is not None else os.environ.get("TEACHER_API_KEY")
        self.timeout = timeout
        if not self.base or not self.model:
            raise RuntimeError("set TEACHER_BASE_URL and TEACHER_MODEL in the environment")

    def _url(self) -> str:
        base = self.base[:-3] if self.base.endswith("/v1") else self.base
        return f"{base}/v1/chat/completions"

    def chat(self, messages: list[dict], **params) -> tuple[str, str | None]:
        body = {"model": self.model, "messages": messages, **params}
        req = urllib.request.Request(self._url(), data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        if self.key:
            req.add_header("Authorization", f"Bearer {self.key}")
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            out = json.load(r)
        msg = out["choices"][0]["message"]
        return msg.get("content") or "", msg.get("reasoning_content") or msg.get("reasoning")


def default_grader(item: dict, answer: str) -> dict:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from sweep.grade import grade_answer  # lazy: only needed when generating

    return grade_answer(item, answer, judge=None)


def is_pass(grade: dict) -> bool:
    return (grade or {}).get("detail", {}).get("pass") is True


def generate(seeds: list[dict], client, grader=None, *, license_tag: str = DEFAULT_LICENSE,
             producer: str = "teacher", params: dict | None = None) -> tuple[list[dict], list[dict]]:
    """Answer each seed with the teacher, keep only grader-verified correct answers."""
    grader = grader or default_grader
    params = params or {}
    kept, rejects = [], []
    for s in seeds:
        sid = s.get("id") or "?"

        def reject(why):
            rejects.append({"origin": f"seed:{sid}", "source": "teacher", "reason": why})

        q = str(s.get("question") or "").strip()
        topic = norm_topic(s.get("topic"))
        grading = s.get("grading") or {}
        if not q:
            reject("missing question"); continue
        if topic not in TOPICS:
            reject(f"unknown topic {s.get('topic')!r}"); continue
        if grading.get("type") not in RULE_TYPES:
            reject("seed has no rule grading (exact/numeric/rubric)"); continue
        if not s.get("key_verified"):
            reject("seed key not verified"); continue
        msgs = [{"role": "system", "content": s.get("system") or DEFAULT_SYSTEM},
                {"role": "user", "content": q}]
        try:
            answer, reasoning = client.chat(msgs, **params)
        except Exception as e:  # network / server errors: record the type only
            reject(f"teacher call failed: {type(e).__name__}"); continue
        if not answer.strip():
            reject("empty teacher answer"); continue
        grade = grader({"id": sid, "grading": grading, "messages": msgs}, answer)
        if not is_pass(grade):
            reject(f"grader marked incorrect ({grade.get('method', '?')})"); continue
        rec = make_record(q, answer, topic=topic, source="teacher", license=license_tag,
                          producer=producer, origin=f"seed:{sid}", reviewer=s.get("reviewer"),
                          key_verified=True, reasoning=reasoning, system=s.get("system") or DEFAULT_SYSTEM,
                          grading=grading, difficulty=s.get("difficulty"),
                          id=f"teacher-{sid}" if s.get("id") else None)
        rec["provenance"]["grade"] = {"method": grade.get("method"), "score": grade.get("score")}
        kept.append(rec)
    return kept, rejects


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="generate grader-verified teacher records")
    ap.add_argument("--seeds", required=True, help="JSONL of seeds with question, topic, grading, key_verified")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rejects", default=None)
    ap.add_argument("--license-tag", default=DEFAULT_LICENSE)
    ap.add_argument("--producer", default="teacher:current-pick")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.6)
    args = ap.parse_args(argv)
    seeds = [json.loads(l) for l in open(args.seeds, encoding="utf-8") if l.strip()]
    client = OpenAIClient()
    kept, rejects = generate(seeds, client, license_tag=args.license_tag, producer=args.producer,
                             params={"max_tokens": args.max_tokens, "temperature": args.temperature})
    with open(args.out, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r) + "\n")
    if args.rejects:
        with open(args.rejects, "w", encoding="utf-8") as f:
            for r in rejects:
                f.write(json.dumps(r) + "\n")
    print(f"seeds={len(seeds)} kept={len(kept)} rejected={len(rejects)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
