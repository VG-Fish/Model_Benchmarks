"""Reload-and-evaluate, run as its own process/job after training:
load the 4-bit base fresh, attach the saved adapter with PeftModel.from_pretrained, then
greedy-generate on the held-out questions with the adapter disabled ("base") and enabled
("adapter"), score both automatically, and save every output verbatim.

    ./ctr python quant_qlora/qlora/eval_adapter.py --model google/gemma-4-E2B-it \
        --adapter outputs/e2b/adapter --out outputs/e2b/eval
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import torch

from common import (
    HERE, current_rss_gb, gpu_info, lib_versions, load_4bit_model, prefetch, prompt_ids, read_jsonl,
    rss_gb, write_json,
)
from score import aggregate, score_reply


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-4-E2B-it")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--data", default=str(HERE / "data/heldout.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--latency-probe", type=int, default=3,
                    help="also time the first N questions one at a time (batch size 1) per mode")
    return ap.parse_args()


_CHANNEL = re.compile(r"<\|channel>.*?<channel\|>", re.S)


def clean(raw: str) -> str:
    raw = _CHANNEL.sub("", raw)
    for t in ("<turn|>", "<eos>", "<pad>", "<bos>", "<|turn>model"):
        raw = raw.replace(t, "")
    return raw.strip()


@torch.no_grad()
def generate(model, tok, gcfg, questions: list[str], bs: int, stop_ids: set[int]):
    pad = tok.pad_token_id
    results, batch_times = [], []
    for i in range(0, len(questions), bs):
        enc = [prompt_ids(tok, q) for q in questions[i:i + bs]]
        L = max(len(e) for e in enc)
        ids = torch.full((len(enc), L), pad, dtype=torch.long)
        att = torch.zeros((len(enc), L), dtype=torch.long)
        for j, e in enumerate(enc):  # left padding
            ids[j, L - len(e):] = torch.tensor(e)
            att[j, L - len(e):] = 1
        ids, att = ids.cuda(), att.cuda()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model.generate(input_ids=ids, attention_mask=att, generation_config=gcfg)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        batch_times.append({"batch_size": len(enc), "seconds": round(dt, 2)})
        for j in range(len(enc)):
            gen = out[j, L:].tolist()
            n = len(gen)
            for k, t in enumerate(gen):
                if t in stop_ids:
                    n = k
                    break
            hit_max = n == len(gen) and len(gen) >= gcfg.max_new_tokens
            raw = tok.decode(gen[:n], skip_special_tokens=False)
            results.append({"text": clean(tok.decode(gen[:n], skip_special_tokens=True)),
                            "raw": raw, "n_tokens": n, "hit_max_tokens": hit_max,
                            "batch_seconds": round(dt, 2), "batch_size": len(enc)})
    return results, batch_times


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    items = read_jsonl(args.data)
    questions = [it["messages"][1]["content"] for it in items]

    print(f"[eval] loading fresh 4-bit base {args.model} ...", flush=True)
    model, tok, load_stats = load_4bit_model(args.model)
    print(f"[eval] load stats: {load_stats}", flush=True)

    from peft import PeftModel
    from safetensors.torch import load_file

    t0 = time.perf_counter()
    for f in Path(args.adapter).iterdir():  # make pages resident (GB10 mmap->GPU copy workaround)
        prefetch(f)
    model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
    attach_s = time.perf_counter() - t0
    model.eval()
    # Prove the weights really came from disk: compare checksums of the file and the live modules.
    saved = load_file(str(Path(args.adapter) / "adapter_model.safetensors"))
    live = {n: p for n, p in model.named_parameters() if "lora_" in n}
    saved_sum = sum(t.float().abs().sum().item() for t in saved.values())
    live_sum = sum(p.float().abs().sum().item() for p in live.values())
    nonzero_B = sum(int(p.abs().sum().item() > 0) for n, p in live.items() if "lora_B" in n)
    n_B = sum(1 for n in live if "lora_B" in n)
    acfg = json.load(open(Path(args.adapter) / "adapter_config.json"))
    reload_check = {
        "adapter_path": str(Path(args.adapter).resolve()),
        "attach_time_s": round(attach_s, 2),
        "saved_tensors": len(saved), "live_lora_params": len(live),
        "saved_abs_sum": round(saved_sum, 3), "live_abs_sum": round(live_sum, 3),
        "checksums_match": abs(saved_sum - live_sum) <= 1e-3 * max(1.0, saved_sum),
        "lora_B_nonzero": f"{nonzero_B}/{n_B}",
        "adapter_config_base_model": acfg.get("base_model_name_or_path"),
        "adapter_config_target_modules": acfg.get("target_modules"),
    }
    print(f"[eval] reload check: {reload_check}", flush=True)
    assert reload_check["checksums_match"] and nonzero_B == n_B > 0

    gcfg = copy.deepcopy(model.generation_config)
    gcfg.do_sample = False
    gcfg.temperature = gcfg.top_p = gcfg.top_k = None
    gcfg.max_new_tokens = args.max_new_tokens
    gcfg.pad_token_id = tok.pad_token_id
    eos = gcfg.eos_token_id
    stop_ids = set(eos if isinstance(eos, list) else [eos])
    print(f"[eval] greedy, max_new_tokens={args.max_new_tokens}, stop ids {sorted(stop_ids)}", flush=True)

    torch.cuda.reset_peak_memory_stats()
    gens, timing, probes = {}, {}, {}
    for mode in ("base", "adapter"):
        ctx = model.disable_adapter() if mode == "base" else torch.no_grad()
        with ctx:
            t0 = time.perf_counter()
            res, batches = generate(model, tok, gcfg, questions, args.batch_size, stop_ids)
            total = time.perf_counter() - t0
            new_tokens = sum(r["n_tokens"] for r in res)
            timing[mode] = {
                "total_s": round(total, 1), "batches": batches,
                "amortized_latency_s_per_question": round(total / len(res), 2),
                "generated_tokens": new_tokens,
                "throughput_tokens_per_s": round(new_tokens / total, 1),
                "mean_new_tokens": round(new_tokens / len(res), 1),
                "n_hit_max_tokens": sum(r["hit_max_tokens"] for r in res),
            }
            # single-request latency (batch size 1), what one student would wait
            pr = []
            for q in questions[: args.latency_probe]:
                r1, b1 = generate(model, tok, gcfg, [q], 1, stop_ids)
                pr.append({"seconds": b1[0]["seconds"], "new_tokens": r1[0]["n_tokens"],
                           "tokens_per_s": round(r1[0]["n_tokens"] / b1[0]["seconds"], 1)})
            probes[mode] = {
                "per_request": pr,
                "mean_latency_s": round(sum(p["seconds"] for p in pr) / len(pr), 2) if pr else None,
                "mean_tokens_per_s": round(sum(p["tokens_per_s"] for p in pr) / len(pr), 1) if pr else None,
            }
        gens[mode] = res
        print(f"[eval] {mode}: {json.dumps(timing[mode])}", flush=True)
        print(f"[eval] {mode} latency probe (bs=1): {json.dumps(probes[mode])}", flush=True)
    peak_alloc = torch.cuda.max_memory_allocated() / 1024**3
    peak_reserved = torch.cuda.max_memory_reserved() / 1024**3

    rows, scores = [], {"base": [], "adapter": []}
    by_cat = {"base": defaultdict(list), "adapter": defaultdict(list)}
    for i, it in enumerate(items):
        row = {"id": it["id"], "category": it["meta"]["category"], "topic": it["meta"]["topic"],
               "question": questions[i], "reference": it["messages"][2]["content"],
               "answer": it["meta"].get("answer"), "unit": it["meta"].get("unit"),
               "fact_groups": it["meta"].get("fact_groups")}
        for mode in ("base", "adapter"):
            g = gens[mode][i]
            s = score_reply(g["text"], it)
            scores[mode].append(s)
            by_cat[mode][it["meta"]["category"]].append(s)
            row[mode] = {**g, "scores": s}
        rows.append(row)
    with open(out / "generations.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    metrics = {
        "model_id": args.model,
        "args": vars(args),
        "env": {**gpu_info(), **lib_versions()},
        "load": load_stats,
        "reload_check": reload_check,
        "scores": {m: aggregate(scores[m]) for m in scores},
        "scores_by_category": {m: {c: aggregate(v) for c, v in by_cat[m].items()} for m in by_cat},
        "generation": {"decoding": "greedy", "max_new_tokens": args.max_new_tokens,
                       "batch_size": args.batch_size, "timing": timing, "latency_probe_bs1": probes},
        "memory": {
            "gen_peak_cuda_allocated_gb": round(peak_alloc, 2),
            "gen_peak_cuda_reserved_gb": round(peak_reserved, 2),
            "process_peak_rss_gb_lifetime": round(rss_gb(), 2),
            "rss_at_end_gb": round(current_rss_gb(), 2),
        },
    }
    write_json(out / "eval_metrics.json", metrics)
    print(f"[eval] scores: {json.dumps(metrics['scores'], indent=1)}", flush=True)


if __name__ == "__main__":
    main()
