#!/usr/bin/env python3
"""Checks for one NVFP4 checkpoint (serving venv). check_ckpt.sh drives it on a GB10 node.

  eval    answer the 24-question quant_compare set at temperature 0 (thinking off) against a running
          server and save the answers:   check_ckpt.py eval --base-url URL --model NAME --out x.json
  metrics scrape the spec-decode counters: check_ckpt.py metrics --base-url URL --out m.json
  report  compare a checkpoint's answers with the bf16 reference and write <out>.md / <out>.json:
          check_ckpt.py report --key KEY --cand cand.json --ref ref.json --server-log vllm.log \
              --metrics-before m0.json --metrics-after m1.json --out results/KEY/check
Pass rates use quant_compare/checks.py; answer agreement uses quant_compare/analyze.similarity.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
QC = ROOT / "quant_qlora" / "quant_compare"
sys.path.insert(0, str(QC))
from checks import run_checks  # noqa: E402

EVAL = QC / "eval_set.jsonl"
SPEC = ("num_drafts", "num_draft_tokens", "num_accepted_tokens")


def similarity(a: str, b: str) -> dict:
    from analyze import similarity as sim  # quant_compare/analyze.py (stdlib only)
    return sim(a, b)


# ------------------------------------------------------------------ eval
async def run_eval(args) -> dict:
    import httpx
    from client import stream_one  # quant_compare/client.py: temp 0, top_p 1, seed 0, thinking off

    items = [json.loads(l) for l in EVAL.read_text().splitlines() if l.strip()]
    url = args.base_url.rstrip("/") + "/chat/completions"
    sem = asyncio.Semaphore(args.conc)
    recs: list = [None] * len(items)
    async with httpx.AsyncClient(timeout=httpx.Timeout(None)) as cl:
        await stream_one(cl, url, args.model, [{"role": "user", "content": "Say hello in five words."}], 16)

        async def one(i, it):
            async with sem:
                r = await stream_one(cl, url, args.model, it["messages"], args.max_tokens)
                r.pop("chunk_times_s", None)
                recs[i] = {"id": it["id"], "category": it["category"], **r}
        t0 = time.time()
        await asyncio.gather(*(one(i, it) for i, it in enumerate(items)))
    for it, r in zip(items, recs):
        r["check"] = run_checks(r.get("answer", ""), it["checks"]) if "error" not in r else {"pass": False}
    return {"model": args.model, "base_url": args.base_url, "max_tokens": args.max_tokens,
            "concurrency": args.conc, "wall_s": round(time.time() - t0, 1), "eval_file": str(EVAL),
            "n_pass": sum(r["check"]["pass"] for r in recs), "n": len(recs), "requests": recs}


def scrape_metrics(base_url: str) -> dict:
    url = base_url.rstrip("/").removesuffix("/v1") + "/metrics"
    text = urllib.request.urlopen(url, timeout=10).read().decode()
    out: dict = {}
    for line in text.splitlines():
        m = re.match(r"^vllm:spec_decode_(\w+?)(?:_total)?(\{[^}]*\})? ([0-9.eE+-]+)$", line)
        if not m:
            continue
        name, labels, val = m.group(1), m.group(2) or "", float(m.group(3))
        pos = re.search(r'position="(\d+)"', labels)
        key = f"{name}[{pos.group(1)}]" if pos else name
        out[key] = out.get(key, 0.0) + val
    return out


# ------------------------------------------------------------------ report
def kernel_lines(log_text: str) -> dict:
    sel = sorted({re.sub(r"^.*?(Selected|Using) ", r"\1 ", l).strip()
                  for l in log_text.splitlines()
                  if re.search(r"(Selected \w+ for|Using \w+ for \w*(FP4|FP8|fp4|fp8))", l)})
    fp4 = [l for l in sel if re.search(r"fp4", l, re.I)]
    fp8 = [l for l in sel if re.search(r"fp8", l, re.I) and l not in fp4]
    quant = sorted({re.sub(r"^.*?(quantization=\S+).*$", r"\1", l).strip()
                    for l in log_text.splitlines() if "quantization=" in l})[:3]
    mtp = [l.strip()[-200:] for l in log_text.splitlines()
           if re.search(r"(?i)(qwen3_5_mtp|drafter|speculative|SpecDecoding metrics)", l)]
    errs = [l.strip()[-300:] for l in log_text.splitlines() if re.search(r"\b(ERROR|Traceback)\b", l)]
    return {"selected": sel, "fp4": fp4, "fp8": fp8, "quant": quant, "mtp_lines": mtp[:6] + mtp[-3:],
            "errors": errs[:10]}


def mtp_stats(m0: dict, m1: dict) -> dict:
    d = {k: m1.get(k, 0.0) - m0.get(k, 0.0) for k in set(m0) | set(m1)}
    drafts, dtoks, acc = (d.get(k, 0.0) for k in SPEC)
    per_pos = {k: v for k, v in d.items() if k.startswith("num_accepted_tokens_per_pos")}
    return {"drafts": int(drafts), "draft_tokens": int(dtoks), "accepted_tokens": int(acc),
            "acceptance_rate": round(acc / dtoks, 4) if dtoks else None,
            "mean_accept_len": round(1 + acc / drafts, 3) if drafts else None,
            "accepted_per_pos": {k: int(v) for k, v in sorted(per_pos.items())}}


def pct(xs, q):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = (len(xs) - 1) * q / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def report(args) -> None:
    cand = json.loads(Path(args.cand).read_text())
    ref = json.loads(Path(args.ref).read_text()) if args.ref and Path(args.ref).exists() else None
    logk = kernel_lines(Path(args.server_log).read_text(errors="replace")) if args.server_log else {}
    m0 = json.loads(Path(args.metrics_before).read_text()) if args.metrics_before else {}
    m1 = json.loads(Path(args.metrics_after).read_text()) if args.metrics_after else {}
    mtp = mtp_stats(m0, m1)
    extra = json.loads(args.extra) if args.extra else {}

    cr = {r["id"]: r for r in cand["requests"]}
    rows, sims = [], []
    cats: dict = {}
    if ref:
        rr = {r["id"]: r for r in ref["requests"]}
        for qid, c in cr.items():
            b = rr.get(qid)
            s = similarity(b.get("answer", ""), c.get("answer", "")) if b else None
            sims.append(s)
            cat = cats.setdefault(c["category"], [0, 0, 0])
            cat[0] += 1
            cat[1] += bool(b and b["check"]["pass"])
            cat[2] += bool(c["check"]["pass"])
            rows.append((qid, b and b["check"]["pass"], c["check"]["pass"], s))
    agree = None
    if sims:
        ok = [s for s in sims if s]
        agree = {"exact": sum(s["exact"] for s in ok), "n": len(ok),
                 "word_ratio_mean": round(statistics.mean(s["word_ratio"] for s in ok), 3),
                 "word_ratio_median": round(statistics.median(s["word_ratio"] for s in ok), 3),
                 "prefix_frac_median": round(statistics.median(s["prefix_frac"] for s in ok), 3),
                 "same_verdict": sum(r[1] == r[2] for r in rows)}
    lat = lambda d, k: pct([r.get(k) for r in d["requests"]], 50)  # noqa: E731
    res = {"key": args.key, "ckpt": args.ckpt, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "fp4_kernel_lines": logk.get("fp4", []), "fp8_kernel_lines": logk.get("fp8", []),
           "kernel_lines": logk.get("selected", []), "quant_lines": logk.get("quant", []),
           "server_errors": logk.get("errors", []), "mtp": mtp,
           "pass": {"cand": cand["n_pass"], "ref": ref["n_pass"] if ref else None, "n": cand["n"]},
           "per_category": cats, "agreement": agree,
           "decode_tok_s_median": {"cand": lat(cand, "decode_tok_s"), "ref": lat(ref, "decode_tok_s") if ref else None},
           "length_capped": {"cand": sum(r.get("finish_reason") == "length" for r in cand["requests"]),
                             "ref": sum(r.get("finish_reason") == "length" for r in ref["requests"]) if ref else None},
           **extra}
    gates = {"fp4_kernel": bool(res["fp4_kernel_lines"]),
             "mtp_accepts": bool(mtp["accepted_tokens"] and mtp["accepted_tokens"] > 0),
             "pass_rate_within_2": ref is not None and cand["n_pass"] >= ref["n_pass"] - 2}
    res["gates"] = gates
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(res, indent=1))

    L = [f"# {args.key}: NVFP4 checkpoint check", "",
         f"Checkpoint `{args.ckpt}`. {extra.get('job_note', '')}".strip(), "",
         "| check | result |", "| --- | --- |",
         f"| FP4 kernel in vLLM log | {'yes' if gates['fp4_kernel'] else '**NO**'}: "
         f"{'<br>'.join('`' + l + '`' for l in res['fp4_kernel_lines']) or 'none'} |",
         f"| FP8 kernel (attention) | {'<br>'.join('`' + l + '`' for l in res['fp8_kernel_lines']) or 'none'} |",
         f"| MTP k={extra.get('mtp_k', 1)} acceptance | {'yes' if gates['mtp_accepts'] else '**NO**'}: "
         f"{mtp['accepted_tokens']}/{mtp['draft_tokens']} draft tokens accepted "
         f"({(mtp['acceptance_rate'] or 0) * 100:.1f}%), mean acceptance length {mtp['mean_accept_len']} |",
         f"| 24-question pass (temp 0, thinking off) | NVFP4 {cand['n_pass']}/{cand['n']} vs bf16 "
         f"{ref['n_pass'] if ref else '?'}/{cand['n']} |"]
    if agree:
        L.append(f"| answer agreement vs bf16 | {agree['exact']}/{agree['n']} identical, same pass/fail on "
                 f"{agree['same_verdict']}/{agree['n']}, word-similarity mean {agree['word_ratio_mean']} "
                 f"(median {agree['word_ratio_median']}), median common prefix {agree['prefix_frac_median']:.0%} |")
    L.append(f"| decode tok/s median (conc {cand['concurrency']}) | NVFP4 {res['decode_tok_s_median']['cand'] or 0:.1f}"
             f" vs bf16 {res['decode_tok_s_median']['ref'] or 0:.1f} |")
    for k in ("serving_mem_gib", "weights_gib", "startup_s"):
        if k in extra:
            L.append(f"| {k} | {extra[k]} |")
    if cats:
        L += ["", "| category | n | bf16 pass | NVFP4 pass |", "| --- | --- | --- | --- |"]
        L += [f"| {c} | {v[0]} | {v[1]} | {v[2]} |" for c, v in cats.items()]
    flips = [r for r in rows if r[1] != r[2]]
    if flips:
        L += ["", "Pass/fail flips (bf16 -> NVFP4): " + ", ".join(
            f"`{q}` {'pass' if a else 'fail'}->{'pass' if b else 'fail'}" for q, a, b, _ in flips)]
    if res["server_errors"]:
        L += ["", "Server log errors:", *[f"- `{e}`" for e in res["server_errors"][:5]]]
    L += ["", f"Gates: {json.dumps(gates)}. Raw: `{out.with_suffix('.json').name}`, answers `{Path(args.cand).name}`."]
    out.with_suffix(".md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--base-url", required=True)
    e.add_argument("--model", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--max-tokens", type=int, default=1024)
    e.add_argument("--conc", type=int, default=8)
    m = sub.add_parser("metrics")
    m.add_argument("--base-url", required=True)
    m.add_argument("--out", required=True)
    r = sub.add_parser("report")
    r.add_argument("--key", required=True)
    r.add_argument("--ckpt", default="")
    r.add_argument("--cand", required=True)
    r.add_argument("--ref", default="")
    r.add_argument("--server-log", default="")
    r.add_argument("--metrics-before", default="")
    r.add_argument("--metrics-after", default="")
    r.add_argument("--extra", default="", help="JSON merged into the result (mtp_k, serving_mem_gib, ...)")
    r.add_argument("--out", required=True, help="path stem; writes .md and .json")
    args = ap.parse_args()
    if args.cmd == "eval":
        res = asyncio.run(run_eval(args))
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(f"eval: {res['n_pass']}/{res['n']} pass in {res['wall_s']} s -> {args.out}")
    elif args.cmd == "metrics":
        Path(args.out).write_text(json.dumps(scrape_metrics(args.base_url), indent=1))
    else:
        report(args)


if __name__ == "__main__":
    main()
