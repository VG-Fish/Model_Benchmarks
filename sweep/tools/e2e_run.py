"""End-to-end check of the MCP tool path against a live vLLM server (sweep/tools/e2e.sbatch).

  run      ask every question in e2e_questions.jsonl, with or without tools, write records
  compare  check two runs give identical answers and identical tool logs (args, ok, result)
  report   one summary row per run: accuracy, tool calls/question, time in tools, latency

  python -m sweep.tools.e2e_run run --base-url URL --model NAME --mode tools --thinking off \
      --conc 1 --out results.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
QUESTIONS = HERE / "e2e_questions.jsonl"
WARMUP = [{"role": "system", "content": "You are a teaching assistant for an electrical "
           "engineering course. End with 'Final answer: <number> <unit>'."},
          {"role": "user", "content": "What current flows through a 2.2 kΩ resistor with 5 V "
           "across it? Give the answer in mA."}]
_NUM = r"[-+−]?(?:\d[\d,]*\.?\d*|\.\d+)(?:\s*[eE][-+−]?\d+|\s*[×x\*]\s*10\^?\s*\(?[-+−]?\d+\)?)?"
FINAL_RE = re.compile(r"final answer\s*[:：]?\s*\**\s*\$?\s*(" + _NUM + ")", re.IGNORECASE)


def parse_number(s: str) -> float | None:
    s = s.replace("−", "-").replace(",", "").replace(" ", "")
    m = re.match(r"^([-+]?(?:\d+\.?\d*|\.\d+))(?:[eE]([-+]?\d+)|[×x\*]10\^?\(?([-+]?\d+)\)?)?$", s)
    if not m:
        return None
    exp = m.group(2) or m.group(3)
    return float(m.group(1)) * (10 ** int(exp) if exp else 1)


def grade(answer_text: str, grading: dict) -> tuple[float | None, bool]:
    hits = FINAL_RE.findall(answer_text or "")
    if not hits:
        return None, False
    val = parse_number(hits[-1])
    if val is None:
        return None, False
    ref = grading["answer"]
    return val, abs(val - ref) <= grading.get("rel_tol", 0.01) * abs(ref)


def extra_body(thinking: str, budget: int | None) -> dict:
    if thinking == "off":
        return {"chat_template_kwargs": {"enable_thinking": False}}
    body: dict = {"chat_template_kwargs": {"enable_thinking": True}}
    if budget:
        body["thinking_token_budget"] = budget
    return body


async def cmd_run(a) -> None:
    from openai import AsyncOpenAI

    from sweep.tools.loop import run_with_tools
    from sweep.tools.mcp_client import MCPToolbox

    qs = [json.loads(l) for l in Path(a.questions).read_text().splitlines() if l.strip()]
    if a.limit:
        qs = qs[:a.limit]
    client = AsyncOpenAI(base_url=a.base_url, api_key="none", timeout=1800, max_retries=0)
    body = extra_body(a.thinking, a.budget)
    tb = MCPToolbox() if a.mode == "tools" else None
    if tb is not None:
        await tb.start()
    try:
        kw = dict(max_tokens=a.max_tokens, temperature=0.0, seed=a.seed, max_rounds=a.max_rounds)
        warm = await run_with_tools(client, a.model, WARMUP, body, tb, **kw)  # not recorded
        if warm["error"]:
            print(f"warm-up failed: {warm['error']}", file=sys.stderr)
            sys.exit(4)
        sem = asyncio.Semaphore(a.conc)
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        f = out.open("w")

        async def one(q: dict) -> dict:
            async with sem:
                if time.time() > a.deadline_epoch:
                    return {}
                rec = await run_with_tools(client, a.model, q["messages"], body, tb, **kw)
            val, ok = grade(rec["answer_text"], q["grading"])
            row = {"question_id": q["id"], "tag": a.tag, "mode": a.mode, "thinking": a.thinking,
                   "budget": a.budget, "concurrency": a.conc, "temperature": 0.0, "seed": a.seed,
                   "final_value": val, "expected": q["grading"]["answer"], "correct": ok, **rec}
            f.write(json.dumps(row) + "\n")
            f.flush()
            return row

        rows = [r for r in await asyncio.gather(*(one(q) for q in qs)) if r]
        f.close()
    finally:
        if tb is not None:
            await tb.aclose()
    print(json.dumps(summarize(rows, a.tag)))


def summarize(rows: list[dict], tag: str) -> dict:
    n = len(rows)
    if not n:
        return {"tag": tag, "n": 0}
    tot = sorted(r["total_s"] for r in rows)
    return {
        "tag": tag, "n": n, "accuracy": round(sum(r["correct"] for r in rows) / n, 3),
        "tool_calls_per_q": round(sum(len(r["tool_calls"]) for r in rows) / n, 2),
        "tool_errors": sum(not c["ok"] for r in rows for c in r["tool_calls"]),
        "tool_time_s_mean": round(statistics.mean(r["tool_time_s"] for r in rows), 3),
        "tool_rtt_s_mean": round(statistics.mean([c["rtt_s"] for r in rows for c in r["tool_calls"]]
                                                 or [0]), 4),
        "tool_share_of_total": round(sum(r["tool_time_s"] for r in rows)
                                     / max(1e-9, sum(r["total_s"] for r in rows)), 4),
        "total_s_p50": round(statistics.median(tot), 2), "total_s_max": round(tot[-1], 2),
        "ttfa_s_p50": round(statistics.median([r["ttfa_s"] for r in rows if r["ttfa_s"] is not None]
                                              or [0]), 2),
        "rounds_mean": round(statistics.mean(r["n_rounds"] for r in rows), 2),
        "think_mean": round(statistics.mean(r["reasoning_tokens"] for r in rows)),
        "answer_tokens_mean": round(statistics.mean(r["answer_tokens"] for r in rows)),
        "errors": sum(bool(r["error"]) for r in rows),
        "hit_cap": sum(bool(r["hit_cap"]) for r in rows),
        "unparsed_tool_markup": sum(bool(r.get("unparsed_tool_markup")) for r in rows),
        "tools_used": sorted({c["tool"] for r in rows for c in r["tool_calls"]}),
    }


def load(path: str) -> dict[str, dict]:
    return {r["question_id"]: r for r in map(json.loads, Path(path).read_text().splitlines())}


def cmd_compare(a) -> int:
    x, y = load(a.a), load(a.b)
    same_ans = same_tools = 0
    diffs = []
    for qid in sorted(set(x) | set(y)):
        if qid not in x or qid not in y:
            diffs.append(f"{qid}: missing in one run")
            continue
        ta = [(c["tool"], c["args"], c["ok"], c["result"]) for c in x[qid]["tool_calls"]]
        tb = [(c["tool"], c["args"], c["ok"], c["result"]) for c in y[qid]["tool_calls"]]
        sa = x[qid]["answer_text"] == y[qid]["answer_text"]
        st = ta == tb
        same_ans += sa
        same_tools += st
        if not (sa and st):
            diffs.append(f"{qid}: answer_same={sa} tool_log_same={st}")
    n = len(set(x) | set(y))
    res = {"a": a.a, "b": a.b, "n": n, "identical_answers": same_ans,
           "identical_tool_logs": same_tools, "diffs": diffs}
    print(json.dumps(res, indent=1))
    return 0 if same_ans == same_tools == n else 1


def cmd_report(a) -> None:
    for p in a.files:
        rows = list(load(p).values())
        print(json.dumps(summarize(rows, rows[0]["tag"] if rows else p)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--base-url", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--mode", choices=["tools", "notools"], required=True)
    r.add_argument("--thinking", choices=["off", "on"], default="off")
    r.add_argument("--budget", type=int, default=None, help="thinking_token_budget per request")
    r.add_argument("--max-tokens", type=int, default=4096, help="completion budget per question")
    r.add_argument("--max-rounds", type=int, default=6)
    r.add_argument("--conc", type=int, default=1)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--questions", default=str(QUESTIONS))
    r.add_argument("--tag", default="")
    r.add_argument("--deadline-epoch", type=float, default=float("inf"))
    r.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    rp = sub.add_parser("report")
    rp.add_argument("files", nargs="+")
    a = ap.parse_args()
    if a.cmd == "run":
        asyncio.run(cmd_run(a))
    elif a.cmd == "compare":
        sys.exit(cmd_compare(a))
    else:
        cmd_report(a)


if __name__ == "__main__":
    main()
