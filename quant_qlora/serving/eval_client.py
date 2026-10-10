"""Evaluate one running vLLM server (OpenAI-compatible API) on the QLoRA held-out set, with and
without the LoRA adapter, so the numbers are directly comparable with qlora/results/<tag>/metrics.json
(HF transformers + PEFT on the NF4 base).

Reused unchanged from ../qlora: common.prompt_messages / prompt_ids (system prompt + chat format),
data/heldout.jsonl, score.score_reply / aggregate, and eval_adapter.clean (same post-processing).
Decoding matches the HF eval: greedy (temperature 0), max_tokens 512, thinking off.

Phases, per served model name (base = --base-name, LoRAs = everything else in --models):
  first   two tiny requests, timed; for a LoRA the first one includes moving it into a GPU slot
  batch   all 32 questions in flight at once (HF eval used batch_size 32)            -> scored
  fixed   LoRA-overhead probe with identical work: one prompt, ignore_eos, fixed length,
          bs=1 (streamed: decode tok/s) and 32 in flight (aggregate tok/s)
  seq     the first --seq-n questions one at a time, streamed: TTFT, e2e latency, decode tok/s
          (scored too when it covers all 32; also reports agreement with the batch pass)
batch+fixed run for every model before any seq pass, so a deadline only trims latency samples.
Also: server-side prompt render vs. HF tokenizer (must be identical), runtime adapter load timing
(/v1/load_lora_adapter, needs VLLM_ALLOW_RUNTIME_LORA_UPDATING=True), similarity to the HF texts.
"""

from __future__ import annotations

import argparse
import asyncio
import difflib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
QLORA = HERE.parent / "qlora"
sys.path.insert(0, str(QLORA))
from common import prompt_ids, prompt_messages, read_jsonl  # noqa: E402
from eval_adapter import clean  # noqa: E402  (imports torch; fine inside ./ctr)
from score import aggregate, score_reply  # noqa: E402

GEN = {"temperature": 0.0, "top_p": 1.0, "seed": 0, "chat_template_kwargs": {"enable_thinking": False}}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True, help="http://127.0.0.1:PORT")
    ap.add_argument("--config", required=True, help="label, e.g. e2b / w4a16 / bf16")
    ap.add_argument("--models", required=True, help="comma list of served names, in run order")
    ap.add_argument("--base-name", default="co_ta")
    ap.add_argument("--base-ref-mode", default="base",
                    help="HF mode the base name is compared with ('adapter' for a merged checkpoint)")
    ap.add_argument("--ref-tag", required=True, help="qlora/results/<tag> to compare against")
    ap.add_argument("--hf-tokenizer", required=True, help="tokenizer the HF eval used (prompt check)")
    ap.add_argument("--data", default=str(QLORA / "data/heldout.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--seq-n", type=int, default=32)
    ap.add_argument("--fixed-tokens", type=int, default=256)
    ap.add_argument("--fixed-reps", type=int, default=3)
    ap.add_argument("--fixed-batch-tokens", type=int, default=128)
    ap.add_argument("--runtime-load", default="", help="name=path: time /v1/load_lora_adapter")
    ap.add_argument("--deadline-epoch", type=float, default=0)
    ap.add_argument("--meta", default="", help="JSON file with server-side facts to embed")
    return ap.parse_args()


# ---------------------------------------------------------------- requests
async def chat(client, url, model, messages, max_tokens, stream=False, extra=None):
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, **GEN, **(extra or {})}
    t0 = time.perf_counter()
    if not stream:
        r = await client.post(url, json=body)
        dt = time.perf_counter() - t0
        if r.status_code != 200:
            return {"error": f"HTTP {r.status_code}: {r.text[:2000]}", "e2e_s": dt}
        o = r.json()
        ch = o["choices"][0]
        u = o.get("usage") or {}
        return {"raw": ch["message"].get("content") or "", "finish_reason": ch.get("finish_reason"),
                "completion_tokens": u.get("completion_tokens"), "prompt_tokens": u.get("prompt_tokens"),
                "e2e_s": round(dt, 3)}
    body.update(stream=True, stream_options={"include_usage": True})
    parts, ttft, usage, finish = [], None, None, None
    async with client.stream("POST", url, json=body) as r:
        if r.status_code != 200:
            return {"error": f"HTTP {r.status_code}: {(await r.aread()).decode()[:2000]}"}
        async for line in r.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            now = time.perf_counter()
            obj = json.loads(data)
            usage = obj.get("usage") or usage
            for ch in obj.get("choices") or []:
                d = (ch.get("delta") or {}).get("content") or ""
                if d:
                    ttft = ttft if ttft is not None else now - t0
                    parts.append(d)
                finish = ch.get("finish_reason") or finish
    e2e = time.perf_counter() - t0
    n = (usage or {}).get("completion_tokens")
    dec = (n - 1) / (e2e - ttft) if n and n > 1 and ttft is not None and e2e > ttft else None
    return {"raw": "".join(parts), "finish_reason": finish, "completion_tokens": n,
            "prompt_tokens": (usage or {}).get("prompt_tokens"), "ttft_s": round(ttft or 0, 4),
            "e2e_s": round(e2e, 3), "decode_tok_s": round(dec, 2) if dec else None}


async def run_many(base_url, model, msgs_list, max_tokens, concurrency, stream, extra=None):
    url = base_url + "/v1/chat/completions"
    sem = asyncio.Semaphore(concurrency)
    out = [None] * len(msgs_list)
    async with httpx.AsyncClient(timeout=httpx.Timeout(None),
                                 limits=httpx.Limits(max_connections=concurrency + 4)) as c:
        async def one(i, m):
            async with sem:
                out[i] = await chat(c, url, model, m, max_tokens, stream, extra)
        t0 = time.perf_counter()
        if concurrency == 1:
            for i, m in enumerate(msgs_list):
                await one(i, m)
        else:
            await asyncio.gather(*(one(i, m) for i, m in enumerate(msgs_list)))
        wall = time.perf_counter() - t0
    return out, wall


def finish_record(rec, item):
    rec = dict(rec)
    if "error" not in rec:
        rec["text"] = clean(rec["raw"])
        rec["hit_max_tokens"] = rec.get("finish_reason") == "length"
        rec["scores"] = score_reply(rec["text"], item)
    return {"id": item["id"], "category": item["meta"]["category"], **rec}


def score_block(recs):
    ok = [r for r in recs if "scores" in r]
    by_cat = defaultdict(list)
    for r in ok:
        by_cat[r["category"]].append(r["scores"])
    return {"n_ok": len(ok), "n_err": len(recs) - len(ok),
            "scores": aggregate([r["scores"] for r in ok]) if ok else None,
            "scores_by_category": {c: aggregate(v) for c, v in by_cat.items()},
            "n_hit_max_tokens": sum(r.get("hit_max_tokens", False) for r in ok)}


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


# ---------------------------------------------------------------- main
def main():
    args = parse_args()
    base_url = args.base_url.rstrip("/")
    items = read_jsonl(args.data)
    msgs = [prompt_messages(it["messages"][1]["content"]) for it in items]
    for it, m in zip(items, msgs):  # the held-out file carries the same system prompt
        assert it["messages"][0]["content"] == m[0]["content"]
    models = [m for m in args.models.split(",") if m]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ref_dir = QLORA / "results" / args.ref_tag
    hf_gen = {r["id"]: r for r in read_jsonl(ref_dir / "generations.jsonl")}
    hf_metrics = json.loads((ref_dir / "metrics.json").read_text())

    res = {"config": args.config, "args": vars(args), "gen_config": GEN,
           "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "server_meta": json.loads(Path(args.meta).read_text()) if args.meta else None,
           "hf_reference": {"path": str(ref_dir), "scores": hf_metrics["eval"]["scores"],
                            "latency_probe_bs1": hf_metrics["eval"]["generation"]["latency_probe_bs1"],
                            "timing": hf_metrics["eval"]["generation"]["timing"]},
           "modes": {}}

    def save():
        out_path.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")

    def left():
        return args.deadline_epoch - time.time() if args.deadline_epoch else 1e9

    with httpx.Client(timeout=120) as c:
        res["v1_models"] = c.get(base_url + "/v1/models").json()
        # 1) the prompt the server renders must equal the HF eval prompt token-for-token
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.hf_tokenizer)
        mism = []
        for it, m in zip(items, msgs):
            r = c.post(base_url + "/tokenize", json={"model": args.base_name, "messages": m,
                                                      "add_generation_prompt": True,
                                                      "chat_template_kwargs": {"enable_thinking": False}})
            srv = r.json().get("tokens")
            hf = prompt_ids(tok, it["messages"][1]["content"])
            if srv != hf:
                mism.append({"id": it["id"], "server_len": len(srv or []), "hf_len": len(hf),
                             "server_head": (srv or [])[:8], "hf_head": hf[:8]})
        res["prompt_check"] = {"n": len(items), "n_identical": len(items) - len(mism),
                               "mismatches": mism[:5], "hf_tokenizer": args.hf_tokenizer}
        print(f"[client] prompt check: {res['prompt_check']['n_identical']}/{len(items)} identical", flush=True)
        save()

        # 2) runtime adapter load (dynamic endpoint), timed end to end
        if args.runtime_load:
            name, path = args.runtime_load.split("=", 1)
            t0 = time.perf_counter()
            r = c.post(base_url + "/v1/load_lora_adapter", json={"lora_name": name, "lora_path": path})
            dt = time.perf_counter() - t0
            rl = {"name": name, "path": path, "status": r.status_code, "body": r.text[:500],
                  "load_s": round(dt, 3)}
            if r.status_code == 200:
                firsts = []
                for _ in range(2):
                    rec, w = asyncio.run(run_many(base_url, name, [[{"role": "user", "content": "Hi"}]], 8, 1, False))
                    firsts.append(round(w, 3))
                rl["first_two_requests_s"] = firsts
                u = c.post(base_url + "/v1/unload_lora_adapter", json={"lora_name": name})
                rl["unload_status"] = u.status_code
            res["runtime_load"] = rl
            print(f"[client] runtime load: {rl}", flush=True)
            save()

    def mode_of(name):
        return args.base_ref_mode if name == args.base_name else "adapter"

    # 3) first-request, batch, fixed for every model
    for name in models:
        kind = "lora" if name != args.base_name else ("merged" if args.base_ref_mode == "adapter" else "base")
        md = res["modes"].setdefault(name, {"kind": kind})
        tiny = [[{"role": "user", "content": "Reply with the single word OK."}]]
        firsts = []
        for _ in range(2):
            _, w = asyncio.run(run_many(base_url, name, tiny, 4, 1, False))
            firsts.append(round(w, 3))
        md["first_two_tiny_requests_s"] = firsts

        recs, wall = asyncio.run(run_many(base_url, name, msgs, args.max_tokens, len(msgs), False))
        recs = [finish_record(r, it) for r, it in zip(recs, items)]
        toks = sum(r.get("completion_tokens") or 0 for r in recs)
        md["batch"] = {"concurrency": len(msgs), "wall_s": round(wall, 2), "generated_tokens": toks,
                       "agg_tok_s": round(toks / wall, 1), "mean_new_tokens": round(toks / len(recs), 1),
                       "mean_e2e_s": mean([r.get("e2e_s") for r in recs]),
                       **score_block(recs), "requests": recs}
        # similarity with the HF + PEFT generation for the same question and mode
        hm = mode_of(name)
        sims, exact, first_line = [], 0, 0
        for r in recs:
            if "text" not in r:
                continue
            h = hf_gen[r["id"]][hm]["text"]
            sims.append(difflib.SequenceMatcher(None, r["text"], h).ratio())
            exact += r["text"] == h
            first_line += r["text"].strip().splitlines()[:1] == h.strip().splitlines()[:1]
        md["vs_hf"] = {"hf_mode": hm, "exact_match": exact, "first_line_match": first_line,
                       "n": len(sims), "mean_char_similarity": mean(sims)}
        sc = md["batch"]["scores"] or {}
        print(f"[client] {name} batch: wall={wall:.1f}s tok/s={md['batch']['agg_tok_s']} "
              f"strict={sc.get('format_strict_rate')} recall={sc.get('fact_recall')} "
              f"noleak={sc.get('no_leak_rate')} vs_hf={md['vs_hf']}", flush=True)
        save()

        # fixed-length overhead probe (same prompt, same token count for every model)
        fx = {"tokens_bs1": args.fixed_tokens, "tokens_batch": args.fixed_batch_tokens}
        ign = {"ignore_eos": True}
        if left() > 300:
            r1, _ = asyncio.run(run_many(base_url, name, [msgs[0]] * args.fixed_reps, args.fixed_tokens,
                                         1, True, ign))
            fx["bs1"] = [{k: r.get(k) for k in ("ttft_s", "e2e_s", "decode_tok_s", "completion_tokens")}
                         for r in r1]
            fx["bs1_mean_decode_tok_s"] = mean([r.get("decode_tok_s") for r in r1])
            fx["bs1_mean_ttft_s"] = mean([r.get("ttft_s") for r in r1])
            rb, wb = asyncio.run(run_many(base_url, name, msgs, args.fixed_batch_tokens, len(msgs), False, ign))
            tb = sum(r.get("completion_tokens") or 0 for r in rb)
            fx["batch32"] = {"wall_s": round(wb, 2), "tokens": tb, "agg_tok_s": round(tb / wb, 1)}
            print(f"[client] {name} fixed: bs1 {fx['bs1_mean_decode_tok_s']} tok/s, "
                  f"bs32 {fx['batch32']['agg_tok_s']} tok/s", flush=True)
        else:
            fx["skipped"] = "deadline"
        md["fixed"] = fx
        save()

    # 4) sequential, streamed, natural lengths
    for name in models:
        md = res["modes"][name]
        recs = []
        for it, m in zip(items[: args.seq_n], msgs[: args.seq_n]):
            if left() < 240:
                md["seq_truncated"] = "deadline"
                break
            r, _ = asyncio.run(run_many(base_url, name, [m], args.max_tokens, 1, True))
            recs.append(finish_record(r[0], it))
        if not recs:
            continue
        ok = [r for r in recs if "text" in r]
        sq = {"n": len(recs), "mean_ttft_s": mean([r.get("ttft_s") for r in ok]),
              "mean_e2e_s": mean([r.get("e2e_s") for r in ok]),
              "mean_decode_tok_s": mean([r.get("decode_tok_s") for r in ok]),
              "mean_new_tokens": mean([r.get("completion_tokens") for r in ok])}
        bt = {r["id"]: r.get("text") for r in md["batch"]["requests"]}
        sq["same_text_as_batch"] = sum(r.get("text") == bt.get(r["id"]) for r in ok)
        if len(recs) == len(items):
            sq.update(score_block(recs))
        sq["requests"] = recs
        md["seq"] = sq
        print(f"[client] {name} seq: n={len(recs)} ttft={sq['mean_ttft_s']} e2e={sq['mean_e2e_s']} "
              f"dec={sq['mean_decode_tok_s']} same_as_batch={sq['same_text_as_batch']}", flush=True)
        save()

    # base vs LoRA outputs must differ (the adapter is really applied)
    if args.base_name in res["modes"]:
        bt = {r["id"]: r.get("text") for r in res["modes"][args.base_name]["batch"]["requests"]}
        for name, md in res["modes"].items():
            if name != args.base_name:
                md["differs_from_base"] = sum(r.get("text") != bt.get(r["id"]) for r in md["batch"]["requests"])
    names = [n for n in res["modes"] if n != args.base_name]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ta = {r["id"]: r.get("text") for r in res["modes"][a]["batch"]["requests"]}
            same = sum(r.get("text") == ta.get(r["id"]) for r in res["modes"][b]["batch"]["requests"])
            res.setdefault("lora_pairs_identical_texts", {})[f"{a}|{b}"] = same
    res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    save()
    print("[client] done", flush=True)


if __name__ == "__main__":
    main()
