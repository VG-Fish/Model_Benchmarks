#!/usr/bin/env python3
"""Streaming benchmark client for an OpenAI-compatible vLLM endpoint.

Phases (results are written to --out after every phase, so partial runs survive):
  warmup      2 short requests, not recorded
  sequential  every eval item once, concurrency 1: TTFT, end-to-end latency, output tokens,
              decode tok/s, and the full answer text
  conc_<N>    the whole eval set again with N requests in flight (asyncio semaphore):
              aggregate output tok/s, request/s, per-request latencies (answers kept too)

Generation config is identical for every model: temperature 0 (greedy), top_p 1,
max_tokens from --max-tokens, seed 0, thinking disabled via chat_template_kwargs.
Prefix caching is expected to be disabled server-side so repeated passes don't hit cache.

Timing definitions (client-side, time.perf_counter):
  ttft_s   request sent -> first streamed chunk with non-empty content
  e2e_s    request sent -> stream closed ([DONE])
  decode_tok_s  (completion_tokens - 1) / (e2e_s - ttft_s)    (tokens after the first)
completion/prompt token counts come from the server's usage block (stream_options.include_usage).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import httpx

GEN_CONFIG = {
    "temperature": 0.0,
    "top_p": 1.0,
    "seed": 0,
    "chat_template_kwargs": {"enable_thinking": False},
}


async def stream_one(client: httpx.AsyncClient, url: str, model: str, messages: list[dict],
                     max_tokens: int) -> dict:
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True}, **GEN_CONFIG}
    parts: list[str] = []
    chunk_t: list[float] = []
    usage = None
    finish = None
    ttft = None
    t0 = time.perf_counter()
    wall0 = time.time()
    async with client.stream("POST", url, json=body) as r:
        if r.status_code != 200:
            text = (await r.aread()).decode(errors="replace")
            return {"error": f"HTTP {r.status_code}: {text[:2000]}"}
        async for line in r.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            now = time.perf_counter()
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                delta = (ch.get("delta") or {}).get("content") or ""
                if delta:
                    if ttft is None:
                        ttft = now - t0
                    parts.append(delta)
                    chunk_t.append(round(now - t0, 4))
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
    e2e = time.perf_counter() - t0
    ctoks = (usage or {}).get("completion_tokens")
    ptoks = (usage or {}).get("prompt_tokens")
    decode = None
    if ctoks and ctoks > 1 and ttft is not None and e2e > ttft:
        decode = (ctoks - 1) / (e2e - ttft)
    return {
        "start_wall": wall0, "ttft_s": ttft, "e2e_s": e2e, "prompt_tokens": ptoks,
        "completion_tokens": ctoks, "decode_tok_s": decode, "finish_reason": finish,
        "n_chunks": len(chunk_t), "chunk_times_s": chunk_t, "answer": "".join(parts),
    }


async def run_phase(items: list[dict], args, concurrency: int, keep_chunk_times: bool) -> dict:
    url = args.base_url.rstrip("/") + "/chat/completions"
    sem = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=concurrency + 2)
    results: list[dict | None] = [None] * len(items)
    async with httpx.AsyncClient(timeout=httpx.Timeout(None), limits=limits) as client:
        async def worker(i: int, it: dict):
            async with sem:
                rec = await stream_one(client, url, args.model, it["messages"], args.max_tokens)
                rec = {"id": it["id"], "category": it["category"], **rec}
                if not keep_chunk_times:
                    rec.pop("chunk_times_s", None)
                results[i] = rec
                tag = f"c{concurrency}"
                print(f"[{tag}] {it['id']:<36} ttft={rec.get('ttft_s') or 0:7.3f}s "
                      f"e2e={rec.get('e2e_s') or 0:7.2f}s out={rec.get('completion_tokens')} "
                      f"dec={rec.get('decode_tok_s') or 0:6.2f} tok/s fin={rec.get('finish_reason')} "
                      f"{rec.get('error', '')}", flush=True)
        t0 = time.perf_counter()
        if concurrency == 1:
            for i, it in enumerate(items):  # strictly sequential, in file order
                await worker(i, it)
        else:
            await asyncio.gather(*(worker(i, it) for i, it in enumerate(items)))
        wall = time.perf_counter() - t0
    ok = [r for r in results if r and "error" not in r]
    out_toks = sum(r["completion_tokens"] or 0 for r in ok)
    in_toks = sum(r["prompt_tokens"] or 0 for r in ok)
    return {
        "concurrency": concurrency, "n_requests": len(items), "n_ok": len(ok),
        "wall_s": wall, "total_output_tokens": out_toks, "total_prompt_tokens": in_toks,
        "agg_output_tok_s": out_toks / wall if wall else None,
        "requests_per_s": len(ok) / wall if wall else None,
        "requests": results,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--conc-levels", default="4,8", help="extra concurrency levels after the sequential pass")
    ap.add_argument("--deadline-epoch", type=float, default=0,
                    help="skip remaining phases if an estimate says they would end after this time")
    ap.add_argument("--limit", type=int, default=0, help="only the first N items (smoke tests)")
    args = ap.parse_args()

    items = [json.loads(l) for l in Path(args.eval).read_text().splitlines() if l.strip()]
    if args.limit:
        items = items[: args.limit]
    out = Path(args.out)
    res: dict = {"base_url": args.base_url, "model": args.model, "max_tokens": args.max_tokens,
                 "gen_config": GEN_CONFIG, "eval_file": args.eval, "n_items": len(items),
                 "phases": {}, "skipped_phases": []}

    def save():
        out.write_text(json.dumps(res, indent=1, ensure_ascii=False))

    warm = [{"id": "warmup", "category": "warmup",
             "messages": [{"role": "user", "content": "Say hello in five words."}]}] * 2
    t = time.time()
    asyncio.run(run_phase(warm, argparse.Namespace(**{**vars(args), "max_tokens": 32}), 1, False))
    res["warmup_s"] = time.time() - t

    t = time.time()
    res["phases"]["sequential"] = asyncio.run(run_phase(items, args, 1, True))
    seq_wall = time.time() - t
    save()

    for c in [int(x) for x in args.conc_levels.split(",") if x.strip()]:
        # crude estimate: the batched pass takes at most the sequential wall / c * 2.5 (the
        # memory-bound decode slows per-request a bit as the batch grows)
        est = seq_wall / c * 2.5
        if args.deadline_epoch and time.time() + est > args.deadline_epoch:
            print(f"skip conc {c}: estimated {est:.0f}s exceeds deadline", flush=True)
            res["skipped_phases"].append({"concurrency": c, "estimated_s": est})
            save()
            continue
        res["phases"][f"conc_{c}"] = asyncio.run(run_phase(items, args, c, False))
        save()
    save()
    print("client done", flush=True)


if __name__ == "__main__":
    main()
