"""LLM judge for answers the rules cannot grade (stdlib only, OpenAI-compatible HTTP).

The judge is a separately served model, never one under test, called only by sweep.grade
after a run has finished. It grades against a fixed rubric prompt at temperature 0 and must
reply with one JSON object {"verdict", "score", "reason"}; a reply that does not parse gets
one retry, then the answer is left ungraded.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

PROMPT_VERSION = "1"
VERDICTS = ("correct", "partially_correct", "incorrect")

SYSTEM_PROMPT = (
    "You grade answers written by a teaching assistant for an undergraduate electrical and "
    "computer engineering lab course. Judge technical correctness and whether the answer "
    "addresses the student's question, using the rubric and the reference answer when they are "
    "given. Ignore style, tone, length and formatting. A tutoring answer that guides the student "
    "instead of stating the final result is fine as long as everything it says is correct. Do "
    "not reward an answer for agreeing with a wrong premise in the question. Reply with a single "
    "JSON object and nothing else."
)

USER_TEMPLATE = """Question (with any course material the assistant was given):
<question>
{question}
</question>

Reference answer or key facts:
<reference>
{reference}
</reference>

Rubric:
<rubric>
{rubric}
</rubric>

Answer to grade:
<answer>
{answer}
</answer>

Grade the answer against the rubric. Reply with exactly one JSON object of this form and nothing else:
{{"verdict": "correct" | "partially_correct" | "incorrect", "score": <number from 0 to 1>, "reason": "<one sentence>"}}
Use score 1 for correct and 0 for incorrect; use a value strictly between 0 and 1 only with partially_correct."""

DEFAULT_RUBRIC = ("The answer is technically correct, directly addresses the student's question, "
                  "and contains no statement that would mislead a student.")

RETRY_PROMPT = ("Your reply could not be used ({error}). Reply with only the JSON object "
                '{{"verdict": ..., "score": ..., "reason": ...}} and nothing else.')


class JudgeError(RuntimeError):
    """The judge could not produce a usable verdict (HTTP failure or unparseable twice)."""


class SelfJudgeError(RuntimeError):
    """The judge model is a model under test."""


# --------------------------------------------------------------------------------------
# model identity (no model grades its own answers)
# --------------------------------------------------------------------------------------

# short name -> spellings (CONTRACTS.md "Names"); lower case
KNOWN_MODELS = {
    "ornith9b": ["ukisai/swift-1.5-ornith-9b", "swift-1.5-ornith-9b", "ornith-9b", "ornith9b"],
    "swift27b": ["ukisai/swift-1.5-qwen3.8-27b", "swift-1.5-qwen3.8-27b", "swift27b"],
    "q36a3b": ["nvidia/qwen3.6-35b-a3b-nvfp4", "qwen3.6-35b-a3b-nvfp4", "qwen3.6-35b-a3b", "q36a3b"],
}


def canonical_model(name: str) -> str:
    """Map an HF id, local path, HF-cache dir, ckpt key or config id to one family name."""
    s = (name or "").strip().rstrip("/").lower()
    m = re.search(r"models--([^/]+)--([^/]+)", s)  # HF cache dir
    if m:
        s = f"{m.group(1)}/{m.group(2)}"
    m = re.search(r"/ckpts/([^/]+)", s)  # /scratch/.../gb10_sweep/ckpts/<ckpt_key>
    if m:
        s = m.group(1)
    cands = [s, s.split("/")[-1], "/".join(s.split("/")[-2:])]
    for short, spellings in KNOWN_MODELS.items():
        for c in cands:
            for sp in spellings:
                if c == sp or c.startswith(sp + "-") or c.startswith(sp + ".") or c.startswith(sp + "_"):
                    return short
    base = s.split("/")[-1]
    m = re.match(r"([a-z0-9][a-z0-9_]*)-(?:bf16|nvfp4|fp8|nf4)-", base)  # <model>-<fmt>-<train>...
    return m.group(1) if m else base


def assert_not_under_test(judge_ids: list[str | None], under_test: set[str] | list[str]) -> None:
    """Raise SelfJudgeError when any judge identity is the same model as one under test."""
    tested = {canonical_model(u): u for u in under_test if u}
    for j in judge_ids:
        if not j:
            continue
        c = canonical_model(j)
        if c in tested:
            raise SelfJudgeError(
                f"judge model {j!r} is the model under test ({tested[c]!r} -> {c}); "
                "no model may grade its own answers, and the judge must not be one under test")


# --------------------------------------------------------------------------------------
# verdict parsing
# --------------------------------------------------------------------------------------

def _strip_think(text: str) -> str:
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    if "</think>" in t:
        t = t.rsplit("</think>", 1)[1]
    return t.strip()


def parse_verdict(text: str | None) -> dict:
    """Strict parse: the whole reply (after a reasoning block and one optional ```json fence)
    must be one JSON object with a known verdict and a score in [0, 1] that agrees with it."""
    if text is None:
        raise ValueError("empty reply")
    s = _strip_think(text)
    m = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", s, flags=re.S)
    if m:
        s = m.group(1)
    try:
        obj = json.loads(s)
    except json.JSONDecodeError as e:
        raise ValueError(f"not a JSON object: {e.msg}") from None
    if not isinstance(obj, dict):
        raise ValueError("reply is JSON but not an object")
    verdict = obj.get("verdict")
    if verdict not in VERDICTS:
        raise ValueError(f"verdict {verdict!r} not in {VERDICTS}")
    score = obj.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or math.isnan(score) \
            or not 0.0 <= score <= 1.0:
        raise ValueError(f"score {score!r} is not a number in [0, 1]")
    if ((verdict == "correct" and score != 1.0) or (verdict == "incorrect" and score != 0.0)
            or (verdict == "partially_correct" and not 0 < score < 1)):
        raise ValueError(f"score {score} contradicts verdict {verdict!r}")
    reason = obj.get("reason", "")
    if not isinstance(reason, str):
        raise ValueError("reason is not a string")
    return {"verdict": verdict, "score": float(score), "reason": reason}


# --------------------------------------------------------------------------------------
# client
# --------------------------------------------------------------------------------------

def render_question(item: dict) -> str:
    """Every non-system turn of the item, the last user turn (with retrieved context) last."""
    turns = [m for m in item.get("messages", []) if m.get("role") != "system"]
    if len(turns) == 1:
        return str(turns[0].get("content", ""))
    return "\n\n".join(f"[{m.get('role')}]\n{m.get('content', '')}" for m in turns)


def build_messages(item: dict, answer: str) -> list[dict]:
    g = item.get("grading") or {}
    user = USER_TEMPLATE.format(
        question=render_question(item),
        reference=g.get("reference") or item.get("reference") or "(none given)",
        rubric=g.get("rubric") or DEFAULT_RUBRIC,
        answer=answer,
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


class Judge:
    """OpenAI-compatible chat client for a separately served judge model."""

    prompt_version = PROMPT_VERSION

    def __init__(self, model: str, base_url: str, api_key: str | None = None,
                 timeout: float = 300.0, max_tokens: int = 1024, extra_body: dict | None = None,
                 http_retries: int = 2, cache_path: str | Path | None = None):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.extra_body = dict(extra_body or {})
        self.http_retries = http_retries
        self.served_root: str | None = None
        self._lock = threading.Lock()
        self._cache: dict[str, dict] = {}
        self.cache_path = Path(cache_path) if cache_path else None
        if self.cache_path and self.cache_path.exists():
            for ln in self.cache_path.read_text().splitlines():
                try:
                    row = json.loads(ln)
                    self._cache[row["key"]] = row["verdict"]
                except (ValueError, KeyError):
                    continue

    # -- identity --------------------------------------------------------------------
    def probe(self) -> str | None:
        """Ask the server which weights back `model` (vLLM /models 'root'); used for the
        self-judging check. Returns None when the server does not say."""
        try:
            data = self._http("GET", "/models")
        except JudgeError:
            return None
        for m in data.get("data", []):
            if m.get("id") == self.model:
                self.served_root = m.get("root") or None
                break
        return self.served_root

    def identities(self) -> list[str]:
        return [x for x in (self.model, self.served_root) if x]

    # -- http ------------------------------------------------------------------------
    def _http(self, method: str, path: str, body: dict | None = None) -> dict:
        url = self.base_url + path
        data = json.dumps(body).encode() if body is not None else None
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        last = None
        for attempt in range(self.http_retries + 1):
            req = urllib.request.Request(url, data=data, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read().decode())
            except urllib.error.HTTPError as e:
                last = f"HTTP {e.code}: {e.read()[:300]!r}"
                if e.code < 500 and e.code != 429:
                    break
            except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError) as e:
                last = f"{type(e).__name__}: {e}"
            if attempt < self.http_retries:
                time.sleep(2 ** attempt)
        raise JudgeError(f"{method} {url} failed: {last}")

    def _chat(self, messages: list[dict]) -> str | None:
        body = {**self.extra_body, "model": self.model, "messages": messages, "temperature": 0.0, "top_p": 1.0,
                "seed": 0, "max_tokens": self.max_tokens, "stream": False}
        data = self._http("POST", "/chat/completions", body)
        try:
            return data["choices"][0]["message"].get("content")
        except (KeyError, IndexError, TypeError):
            raise JudgeError(f"malformed chat response: {str(data)[:300]}") from None

    # -- grading ---------------------------------------------------------------------
    def _key(self, messages: list[dict]) -> str:
        blob = json.dumps([self.model, self.base_url, self.served_root, PROMPT_VERSION,
                           self.max_tokens, self.extra_body, messages],
                          sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def grade(self, item: dict, answer: str) -> dict:
        """Return {"verdict","score","reason","attempts","cached"}; raises JudgeError."""
        messages = build_messages(item, answer)
        key = self._key(messages)
        with self._lock:
            hit = self._cache.get(key)
        if hit is not None:
            return {**hit, "cached": True}
        reply = self._chat(messages)
        try:
            v = parse_verdict(reply)
            attempts = 1
        except ValueError as e:
            retry = messages + [{"role": "assistant", "content": reply or ""},
                                {"role": "user", "content": RETRY_PROMPT.format(error=e)}]
            reply2 = self._chat(retry)
            try:
                v = parse_verdict(reply2)
            except ValueError as e2:
                raise JudgeError(f"unparseable verdict twice: {e}; then {e2}; "
                                 f"last reply {str(reply2)[:200]!r}") from None
            attempts = 2
        v["attempts"] = attempts
        with self._lock:
            self._cache[key] = v
            if self.cache_path:
                with open(self.cache_path, "a") as f:
                    f.write(json.dumps({"key": key, "verdict": v}) + "\n")
        return {**v, "cached": False}
