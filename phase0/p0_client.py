"""Phase 0 client: MTP exact-match, thinking-budget and spec-decode metric checks against one vLLM server.

Subcommands (all talk to an OpenAI-compatible vLLM server):
  answers  run eval questions one at a time at temperature 0, natural length; JSONL of texts + timing,
           plus the spec-decode counter delta for the pass (<out>.metrics.json)
  budget   run questions with per-request thinking_token_budget values; JSONL with reasoning-token
           counts (server usage and /tokenize of the reasoning text) and the raw text around </think>
  metrics  print the spec-decode counters from /metrics as JSON
  compare  exact-match a candidate answers JSONL against a baseline (MTP 0) JSONL

  python phase0/p0_client.py answers --base-url http://127.0.0.1:PORT --model m --out a.jsonl \
      --extra '{"chat_template_kwargs":{"enable_thinking":false}}'
"""
import argparse
import asyncio
import json
import re
import time
import urllib.request

EVAL = "quant_qlora/quant_compare/eval_set.jsonl"
# two per category: concept, numeric, troubleshooting, code, long_context
DEFAULT_IDS = None


def load_items(path, n_per_cat=2, ids=None):
    items = [json.loads(line) for line in open(path)]
    if ids:
        return [x for x in items if x["id"] in ids]
    seen, out = {}, []
    for x in items:
        c = x.get("category")
        if seen.get(c, 0) < n_per_cat:
            seen[c] = seen.get(c, 0) + 1
            out.append(x)
    return out


def http_json(url, payload=None, timeout=60):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def scrape_spec(root):
    """Sum vllm:spec_decode_* counters over label sets, keeping position for per-pos."""
    with urllib.request.urlopen(root + "/metrics", timeout=30) as r:
        text = r.read().decode()
    out, names = {}, set()
    for line in text.splitlines():
        if not line.startswith("vllm:spec_decode"):
            continue
        m = re.match(r"^(vllm:spec_decode[a-z_]*)(\{[^}]*\})?\s+([0-9.eE+-]+)$", line)
        if not m:
            continue
        name, labels, val = m.group(1), m.group(2) or "", float(m.group(3))
        names.add(name)
        pos = re.search(r'position="(\d+)"', labels)
        key = name + (f"[{pos.group(1)}]" if pos else "")
        out[key] = out.get(key, 0.0) + val
    return {"counters": out, "metric_names": sorted(names)}


def spec_summary(before, after):
    b, a = before["counters"], after["counters"]
    d = {k: a.get(k, 0) - b.get(k, 0) for k in a}
    drafts = d.get("vllm:spec_decode_num_drafts_total", 0)
    drafted = d.get("vllm:spec_decode_num_draft_tokens_total", 0)
    acc = d.get("vllm:spec_decode_num_accepted_tokens_total", 0)
    per_pos = {k.split("[")[1].rstrip("]"): v for k, v in d.items()
               if k.startswith("vllm:spec_decode_num_accepted_tokens_per_pos_total[")}
    return {"delta": d, "drafts": drafts, "draft_tokens": drafted, "accepted_tokens": acc,
            "mean_accept_len": (1 + acc / drafts) if drafts else None,
            "draft_accept_rate": (acc / drafted) if drafted else None,
            "per_pos_accept_rate": {p: (v / drafts if drafts else None) for p, v in sorted(per_pos.items())},
            "metric_names": after["metric_names"]}


def _delta_reasoning(d):
    extra = getattr(d, "model_extra", None) or {}
    return (getattr(d, "reasoning_content", None) or getattr(d, "reasoning", None)
            or extra.get("reasoning_content") or extra.get("reasoning"))


async def chat(client, model, messages, max_tokens, extra_body):
    """loadgen.one() timing, but keeps the text."""
    t0 = time.perf_counter()
    ttft = ttfa = None
    rs, cs = [], []
    usage, finish = None, ""
    stream = await client.chat.completions.create(
        model=model, stream=True, max_tokens=max_tokens, temperature=0.0, seed=0,
        messages=messages, stream_options={"include_usage": True}, extra_body=extra_body)
    async for ch in stream:
        if getattr(ch, "usage", None):
            usage = ch.usage
        if not ch.choices:
            continue
        c0 = ch.choices[0]
        r, c = _delta_reasoning(c0.delta), c0.delta.content
        if r or c:
            now = time.perf_counter() - t0
            ttft = ttft if ttft is not None else now
            if c and ttfa is None:
                ttfa = now
            if r:
                rs.append(r)
            if c:
                cs.append(c)
        if c0.finish_reason:
            finish = c0.finish_reason
    total = time.perf_counter() - t0
    details = getattr(usage, "completion_tokens_details", None)
    out = getattr(usage, "completion_tokens", None)
    return dict(ttft_s=ttft, ttfa_s=ttfa, total_s=total, completion_tokens=out,
                usage_reasoning_tokens=getattr(details, "reasoning_tokens", None),
                prompt_tokens=getattr(usage, "prompt_tokens", None), finish_reason=finish,
                reasoning_text="".join(rs), answer_text="".join(cs),
                decode_tok_s=((out - 1) / (total - ttft)) if out and ttft and total > ttft else None)


def count_tokens(root, model, text):
    if not text:
        return 0
    return http_json(root + "/tokenize", {"model": model, "prompt": text, "add_special_tokens": False})["count"]


def root_of(base_url):
    return base_url.rstrip("/").removesuffix("/v1")


async def cmd_answers(a):
    from openai import AsyncOpenAI
    client = AsyncOpenAI(base_url=a.base_url.rstrip("/").removesuffix("/v1") + "/v1", api_key="x", timeout=3600)
    root = root_of(a.base_url)
    items = load_items(a.eval, a.n_per_cat, a.ids)
    extra = json.loads(a.extra) if a.extra else {}
    # one unrecorded warm-up so the first measured request pays no lazy init
    await chat(client, a.model, [{"role": "user", "content": "Say OK."}], 8, extra)
    before = scrape_spec(root)
    t0 = time.time()
    with open(a.out, "w") as f:
        for x in items:
            try:
                r = await chat(client, a.model, x["messages"], a.max_tokens, extra)
                r["reasoning_tokens_tok"] = count_tokens(root, a.model, r["reasoning_text"])
                err = ""
            except Exception as e:  # noqa: BLE001
                r, err = {}, f"{type(e).__name__}: {e}"[:500]
            rec = dict(question_id=x["id"], category=x.get("category"), label=a.label, extra=extra,
                       max_tokens=a.max_tokens, error=err, **r)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"  {x['id']:40s} {r.get('completion_tokens')} tok  {r.get('total_s', 0):.1f}s "
                  f"{r.get('finish_reason')} {err[:80]}", flush=True)
    after = scrape_spec(root)
    s = spec_summary(before, after)
    s.update(label=a.label, wall_s=time.time() - t0, n=len(items))
    json.dump(s, open(a.out.removesuffix(".jsonl") + ".metrics.json", "w"), indent=1)
    print(json.dumps({k: s[k] for k in ("mean_accept_len", "draft_accept_rate", "per_pos_accept_rate", "drafts")}))


async def cmd_budget(a):
    from openai import AsyncOpenAI
    client = AsyncOpenAI(base_url=root_of(a.base_url) + "/v1", api_key="x", timeout=3600)
    root = root_of(a.base_url)
    items = load_items(a.eval, a.n_per_cat, a.ids)
    extra0 = json.loads(a.extra) if a.extra else {}
    tok = None
    if a.raw_check:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)
    before = scrape_spec(root)
    with open(a.out, "w") as f:
        for x in items:
            for b in a.budgets:
                extra = dict(extra0)
                if b >= 0:
                    extra["thinking_token_budget"] = b
                try:
                    r = await chat(client, a.model, x["messages"], a.max_tokens, extra)
                    r["reasoning_tokens_tok"] = count_tokens(root, a.model, r["reasoning_text"])
                    err = ""
                except Exception as e:  # noqa: BLE001
                    r, err = {}, f"{type(e).__name__}: {e}"[:500]
                raw = None
                if tok is not None and not err:
                    # Same request through /v1/completions on the rendered prompt, to see the raw text
                    # (special tokens kept) around the forced end-of-thinking token.
                    kw = (extra.get("chat_template_kwargs") or {})
                    prompt = tok.apply_chat_template(x["messages"], tokenize=False, add_generation_prompt=True, **kw)
                    body = {"model": a.model, "prompt": prompt, "max_tokens": a.max_tokens, "temperature": 0.0,
                            "seed": 0, "skip_special_tokens": False}
                    if b >= 0:
                        body["thinking_token_budget"] = b
                    try:
                        resp = http_json(root + "/v1/completions", body, timeout=3600)
                        text = resp["choices"][0]["text"]
                        i = text.find("</think>")
                        raw = {"has_end_think": i >= 0, "end_think_count": text.count("</think>"),
                               "think_tokens_raw": count_tokens(root, a.model, text[:i]) if i >= 0 else None,
                               "around": text[max(0, i - 120): i + 160] if i >= 0 else text[-200:],
                               "finish_reason": resp["choices"][0].get("finish_reason"),
                               "completion_tokens": resp.get("usage", {}).get("completion_tokens")}
                    except Exception as e:  # noqa: BLE001
                        raw = {"error": f"{type(e).__name__}: {e}"[:300]}
                rec = dict(question_id=x["id"], budget=b, label=a.label, extra=extra, error=err, raw=raw, **r)
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(f"  {x['id']:34s} budget={b:5d} think_tok={r.get('reasoning_tokens_tok')} "
                      f"usage_rt={r.get('usage_reasoning_tokens')} ans_chars={len(r.get('answer_text') or '')} "
                      f"{r.get('finish_reason')} raw_end={raw and raw.get('has_end_think')} {err[:100]}", flush=True)
    s = spec_summary(before, scrape_spec(root))
    s["label"] = a.label
    json.dump(s, open(a.out.removesuffix(".jsonl") + ".metrics.json", "w"), indent=1)


def cmd_compare(a):
    base = {r["question_id"]: r for r in map(json.loads, open(a.baseline))}
    rows = []
    for r in map(json.loads, open(a.candidate)):
        b = base.get(r["question_id"])
        if not b:
            continue
        full_a = (b.get("reasoning_text") or "") + "\x00" + (b.get("answer_text") or "")
        full_b = (r.get("reasoning_text") or "") + "\x00" + (r.get("answer_text") or "")
        same = full_a == full_b
        div = None
        if not same:
            div = next((i for i, (p, q) in enumerate(zip(full_a, full_b)) if p != q), min(len(full_a), len(full_b)))
        rows.append(dict(question_id=r["question_id"], exact=same, first_diff_char=div,
                         len_base=len(full_a), len_cand=len(full_b),
                         answer_exact=(b.get("answer_text") == r.get("answer_text"))))
    n = len(rows)
    out = {"baseline": a.baseline, "candidate": a.candidate, "n": n,
           "exact_match": sum(x["exact"] for x in rows) / n if n else None,
           "answer_exact_match": sum(x["answer_exact"] for x in rows) / n if n else None, "rows": rows}
    print(json.dumps({k: out[k] for k in ("candidate", "n", "exact_match", "answer_exact_match")}))
    for x in rows:
        if not x["exact"]:
            print(f"   diff {x['question_id']}: first diff at char {x['first_diff_char']} of {x['len_base']}/{x['len_cand']}")
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("answers", "budget"):
        p = sp.add_parser(name)
        p.add_argument("--base-url", required=True)
        p.add_argument("--model", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--label", default="")
        p.add_argument("--extra", default="")
        p.add_argument("--eval", default=EVAL)
        p.add_argument("--n-per-cat", type=int, default=2)
        p.add_argument("--ids", nargs="*")
        p.add_argument("--max-tokens", type=int, default=2048)
        if name == "budget":
            p.add_argument("--budgets", nargs="+", type=int, default=[32, 128, 512])
            p.add_argument("--raw-check", action="store_true")
            p.add_argument("--tokenizer", default="")
    p = sp.add_parser("metrics")
    p.add_argument("--base-url", required=True)
    p = sp.add_parser("compare")
    p.add_argument("baseline")
    p.add_argument("candidate")
    p.add_argument("--out")
    a = ap.parse_args()
    if a.cmd == "answers":
        asyncio.run(cmd_answers(a))
    elif a.cmd == "budget":
        asyncio.run(cmd_budget(a))
    elif a.cmd == "metrics":
        print(json.dumps(scrape_spec(root_of(a.base_url)), indent=1))
    else:
        cmd_compare(a)


if __name__ == "__main__":
    main()
