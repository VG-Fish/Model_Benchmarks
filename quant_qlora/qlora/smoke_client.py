"""Serving smoke for a merged checkpoint: send a few chat requests (thinking on and off) to a running
vLLM server, print the answers, and report the MTP speculative-decoding counters from /metrics.

    python smoke_client.py --base-url http://127.0.0.1:PORT --model KEY --out smoke_serve.json
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common import SYSTEM_PROMPT

QUESTIONS = [
    "What should the cutoff be if I build a low-pass with a 4.7 kΩ resistor and a 22 nF cap?",
    "My Bode plot flattens out at high frequency instead of dropping. What could be wrong?",
    "Why do we sweep logarithmically instead of in equal steps?",
    "Why is my measured phase at f_c about -40° instead of -45°?",
]


def post(url: str, body: dict, timeout=600) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def spec_counters(base: str) -> dict:
    txt = urllib.request.urlopen(base.replace("/v1", "") + "/metrics", timeout=10).read().decode()
    out = {}
    for line in txt.splitlines():
        m = re.match(r"^(vllm:spec_decode_[a-z_]+?)(?:_total)?(\{[^}]*\})?\s+([0-9.eE+-]+)$", line)
        if m and "per_pos" not in m.group(1):
            out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(3))
    return out


def one(base: str, model: str, q: str, think: bool, max_tokens: int) -> dict:
    t0 = time.perf_counter()
    r = post(base + "/chat/completions", {
        "model": model, "temperature": 0, "max_tokens": max_tokens, "seed": 0,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": q}],
        "chat_template_kwargs": {"enable_thinking": think}})
    msg = r["choices"][0]["message"]
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    return {"question": q, "thinking": think, "s": round(time.perf_counter() - t0, 1),
            "finish_reason": r["choices"][0]["finish_reason"], "completion_tokens": r["usage"]["completion_tokens"],
            "reasoning_chars": len(reasoning), "answer": msg.get("content") or "", "reasoning_head": reasoning[:300]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    before = spec_counters(args.base_url)
    jobs = [(q, True) for q in QUESTIONS] + [(q, False) for q in QUESTIONS[:2]]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(len(jobs)) as ex:
        res = list(ex.map(lambda j: one(args.base_url, args.model, j[0], j[1], args.max_tokens), jobs))
    wall = time.perf_counter() - t0
    after = spec_counters(args.base_url)
    d = {k: after.get(k, 0) - before.get(k, 0) for k in after}
    drafts = d.get("vllm:spec_decode_num_drafts", 0)
    dtok = d.get("vllm:spec_decode_num_draft_tokens", 0)
    acc = d.get("vllm:spec_decode_num_accepted_tokens", 0)
    spec = {"counters_delta": d, "acceptance_rate": round(acc / dtok, 4) if dtok else None,
            "mean_accept_len": round(1 + acc / drafts, 4) if drafts else None}
    for r in res:
        print(f"--- think={r['thinking']} {r['s']} s, {r['completion_tokens']} tok, finish={r['finish_reason']}, "
              f"reasoning {r['reasoning_chars']} chars\n    Q: {r['question']}\n    A: {r['answer'][:400]!r}")
    print("spec decode:", json.dumps(spec))
    Path(args.out).write_text(json.dumps({"wall_s": round(wall, 1), "spec": spec, "results": res}, indent=2) + "\n")


if __name__ == "__main__":
    main()
