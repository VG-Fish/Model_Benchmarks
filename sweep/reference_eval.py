"""Evaluate a cached reference checkpoint without adding it to the core sweep registry.

This baseline uses greedy decoding, thinking off and no speculative decoding. Model identity,
weight format and verified chat-template controls are supplied explicitly and saved with the run.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import re
import shlex
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from sweep import serverstats
from sweep.client import make_client, run_request, to_record
from sweep.run_eval import (DEFAULT_WARMUP, completion_limit, load_items, prompt_tokens, rel,
                            utc_stamp, warmup_messages)
from sweep.serve import FIXED_FLAGS
from sweep.summarize_run import summarize

ROOT = Path(__file__).resolve().parent.parent


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="pinned local checkpoint path or cached HF ID")
    ap.add_argument("--served-name", required=True)
    ap.add_argument("--model-label", required=True, help="short reference family name")
    ap.add_argument("--fmt", required=True, help="actual format, e.g. bf16, fp8, w4a16")
    ap.add_argument("--parser", default="qwen3")
    ap.add_argument("--adapter", help="adapter path for provenance when serving a LoRA reference")
    ap.add_argument("--diagnostic-only", action="store_true", help="unqualified smoke checkpoint")
    ap.add_argument("--base-url", default=os.environ.get("SWEEP_BASE_URL"))
    ap.add_argument("--server-dir", default=os.environ.get("SWEEP_SERVER_DIR"))
    ap.add_argument("--eval-file", type=Path, default=ROOT / "evals/ece2k7.jsonl")
    ap.add_argument("--warmup-file", type=Path, default=DEFAULT_WARMUP)
    ap.add_argument("--results-root", type=Path, default=ROOT / "results/ece2k7")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--answer-max", type=int, default=2048)
    ap.add_argument("--warmup-max-tokens", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0, help="smoke only; zero evaluates every question")
    ap.add_argument("--deadline-epoch", type=float, default=0)
    ap.add_argument("--request-extras", default='{"chat_template_kwargs":{"enable_thinking":false}}',
                    help="verified thinking-off template kwargs, saved verbatim in run metadata")
    ap.add_argument("--print-serve-args", action="store_true")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--gpu-util", type=float, default=0.85)
    ap.add_argument("--extra-serve-args", default="")
    a = ap.parse_args(argv)
    if (min(a.concurrency, a.answer_max, a.warmup_max_tokens) < 1 or a.limit < 0
            or not math.isfinite(a.deadline_epoch) or a.deadline_epoch < 0
            or not math.isfinite(a.gpu_util) or not 0 < a.gpu_util <= 0.85
            or not 0 < a.port < 65536):
        ap.error("invalid concurrency, token limits, deadline, port or GPU utilization")
    for field in ("model_label", "fmt", "served_name"):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", getattr(a, field)):
            ap.error(f"--{field.replace('_', '-')} must be a simple name without path separators")
    try:
        a.request_extras = json.loads(a.request_extras)
    except json.JSONDecodeError as e:
        ap.error(f"invalid --request-extras: {e}")
    if (not isinstance(a.request_extras, dict)
            or set(a.request_extras) != {"chat_template_kwargs"}
            or not isinstance(a.request_extras["chat_template_kwargs"], dict)
            or a.request_extras["chat_template_kwargs"].get("enable_thinking") is not False):
        ap.error("baseline request extras must contain only chat_template_kwargs with enable_thinking:false")
    if not a.print_serve_args and not a.base_url:
        ap.error("--base-url is required for evaluation")
    return a


def serve_args(a, *, port: int, gpu_util: float) -> list[str]:
    base_name = a.served_name + "-base" if a.adapter else a.served_name
    adapter_flags = ["--enable-lora", "--lora-modules", f"{a.served_name}={a.adapter}"] if a.adapter else []
    return [a.model, "--served-model-name", base_name, "--host", "127.0.0.1", "--port", str(port),
            *FIXED_FLAGS, "--gpu-memory-utilization", f"{min(gpu_util, 0.85):.2f}",
            "--reasoning-parser", a.parser, *adapter_flags, *shlex.split(a.extra_serve_args)]


async def run(a, *, prompt_token_counter=prompt_tokens, runtime_metadata=None) -> int:
    items_all = load_items(a.eval_file)
    items = items_all[:a.limit] if a.limit else items_all
    fingerprint = hashlib.sha256(a.eval_file.read_bytes()).hexdigest()
    models = serverstats.get_json(a.base_url.rstrip("/") + "/models")["data"]
    served = next((m for m in models if m["id"] == a.served_name), None)
    if served is None:
        raise ValueError(f"server serves {[m['id'] for m in models]}, not {a.served_name}")
    max_model_len = served.get("max_model_len") or 16384
    server_dir = Path(a.server_dir).resolve() if a.server_dir else None
    server = serverstats.server_info(server_dir)
    flags_file = server_dir / "serve_args.txt" if server_dir else None
    flags = flags_file.read_text().splitlines() if flags_file and flags_file.exists() else None
    try:
        version = serverstats.get_json(serverstats.root_url(a.base_url) + "/version").get("version")
    except Exception:
        version = None
    train = "qlora" if a.adapter else "base"
    key = f"{a.model_label}-{a.fmt}-{train}"
    cid = f"{key}.off.mtp0"
    run_dir = a.results_root / "runs" / cid / f"eval-{utc_stamp()}"
    run_dir.mkdir(parents=True, exist_ok=False)
    base = dict(config_id=cid, kind="eval", level="off", mechanism="off", budget_tokens=None,
                cap_tokens=None, temperature=0.0, seed=0, concurrency=a.concurrency)
    warmup = {"n": 0, "max_tokens": a.warmup_max_tokens, "s": 0.0, "errors": 0}
    done = errors = 0
    stop_reason = None
    preflight_error = None
    t0 = time.time()
    before = after = {}

    def expired():
        return bool(a.deadline_epoch and time.time() >= a.deadline_epoch)

    async with make_client(a.base_url) as client:
        async def request(messages, qid, max_tokens):
            context = {**base, "question_id": qid}
            try:
                call = run_request(client, a.served_name, messages, context, max_tokens=max_tokens,
                                   extra_body=a.request_extras, sampling={"temperature": 0.0}, seed=0)
                if a.deadline_epoch:
                    rec = await asyncio.wait_for(call, timeout=max(0.001, a.deadline_epoch - time.time()))
                else:
                    rec = await call
            except TimeoutError:
                rec = to_record(context, {"error": "deadline", "finish_reason": ""}, max_tokens=max_tokens)
            if not rec["error"] and rec["finish_reason"] != "stop":
                rec["error"] = f"nonterminal_answer: {rec['finish_reason']}"
            if not rec["error"] and not rec["answer_text"].strip():
                rec["error"] = "empty_answer"
            return rec

        with (run_dir / "records.jsonl").open("w") as output:
            if expired():
                stop_reason = "deadline"
            else:
                warmup_start = time.time()
                messages = warmup_messages(a.warmup_file, items_all, a.concurrency)
                results = await asyncio.gather(*(request(m, f"warmup{i}", a.warmup_max_tokens)
                                                 for i, m in enumerate(messages)))
                warmup.update(n=len(messages), s=round(time.time() - warmup_start, 3),
                              errors=sum(bool(r["error"]) for r in results))
                if warmup["errors"]:
                    stop_reason = "warmup_failed"
                elif expired():
                    stop_reason = "deadline"
                else:
                    # Tokenize before timing so model-specific templates cannot overflow context.
                    jobs = []
                    for item in items:
                        if expired():
                            stop_reason = "deadline"
                            break
                        tokens = prompt_token_counter(a.base_url, a.served_name, item["messages"], a.request_extras)
                        try:
                            jobs.append((item, completion_limit(tokens, max_model_len, a.answer_max)))
                        except ValueError as e:
                            stop_reason, preflight_error = "preflight_failed", str(e)
                            break
                    queue = asyncio.Queue()
                    for job in jobs if stop_reason is None else []:
                        queue.put_nowait(job)
                    before = serverstats.compact(serverstats.metrics_snapshot(a.base_url))
                    t0 = time.time()

                    async def student():
                        nonlocal done, errors, stop_reason
                        while not queue.empty():
                            if expired():
                                stop_reason = "deadline"
                                return
                            item, limit = queue.get_nowait()
                            rec = await request(item["messages"], item["id"], limit)
                            output.write(json.dumps(rec) + "\n")
                            output.flush()
                            done += 1
                            errors += bool(rec["error"])
                            if rec["error"] == "deadline":
                                stop_reason = "deadline"
                    await asyncio.gather(*(student() for _ in range(a.concurrency)))
                    after = serverstats.compact(serverstats.metrics_snapshot(a.base_url))
    t1 = time.time()
    complete = done == len(items) and not stop_reason
    memory = serverstats.serving_mem(server_dir, t0, t1)
    config_file = Path(a.model) / "config.json"
    try:
        config = json.loads(config_file.read_text())
    except (OSError, ValueError):
        config = {}
    text_config = config.get("text_config") or config
    dtype_flags = {"dtype": "auto", "quantization": "auto"}
    for option in dtype_flags:
        flag = "--" + option
        if flags and flag in flags and flags.index(flag) + 1 < len(flags):
            dtype_flags[option] = flags[flags.index(flag) + 1]
    runtime = {"engine": "vllm", "ctr_path": str((ROOT / "ctr").resolve()),
               "code_root": str(ROOT), "python_executable": sys.executable,
               "python_version": sys.version.split()[0], "vllm_version": version,
               "dtype_flags": dtype_flags, "model_dtype": text_config.get("dtype")
               or text_config.get("torch_dtype") or config.get("dtype") or config.get("torch_dtype"),
               "weight_format": a.fmt, "quantization_config": config.get("quantization_config")}
    meta = {"config_id": cid, "ckpt_key": key, "model": a.model_label, "fmt": a.fmt, "train": train,
            "level": "off", "k": 0, "option": None, "kind": "eval", "mechanism": "off",
            "budget_tokens": None, "cap_tokens": None, "request_extras": a.request_extras,
            "sampling": "greedy", "sampling_params": {"temperature": 0.0}, "seeds": [0], "n_samples": 1,
            "concurrency": a.concurrency, "answer_max_tokens": a.answer_max, "max_model_len": max_model_len,
            "eval_file": rel(a.eval_file), "eval_sha256": fingerprint,
            "eval_sha256_16": fingerprint[:16], "n_questions": len(items), "n_requests": len(items),
            "n_done": done, "n_errors": errors, "complete": complete, "stop_reason": stop_reason,
            "preflight_error": preflight_error,
            "checkpoint_path": a.model, "adapter_path": a.adapter, "served_model_name": a.served_name,
            "reasoning_parser": a.parser, "served_flags": flags, "vllm_version": version,
            "server_dir": str(server_dir) if server_dir else None, "node": socket.gethostname(),
            "job_id": os.environ.get("SLURM_JOB_ID"), "judge": None, "judge_base_url": None,
            "start_utc": datetime.fromtimestamp(t0, timezone.utc).isoformat(),
            "end_utc": datetime.fromtimestamp(t1, timezone.utc).isoformat(),
            "start_epoch": t0, "end_epoch": t1, "wall_s": round(t1 - t0, 3), "warmup": warmup,
            "spec_decode_before": before, "spec_decode_after": after, "mtp_mean_accept_len": None,
            "serving_mem_gib": memory.get("serving_mem_gib"), "mem": memory,
            "reference_baseline": True, "diagnostic_only": a.diagnostic_only, "runtime": runtime}
    for key, value in (runtime_metadata or {}).items():
        if key == "runtime":
            meta["runtime"].update(value)
        elif key in meta:
            raise ValueError(f"runtime metadata cannot replace run provenance field {key!r}")
        else:
            meta[key] = value
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    summary = summarize(run_dir, do_grade=complete)
    print(json.dumps({"run_dir": str(run_dir), "complete": complete, "n_errors": errors,
                      "score": summary["eval_score"], "p90_total_s": summary["p90_total_s"],
                      "grade_error": summary["grade_error"]}), flush=True)
    return int(not complete or bool(errors) or bool(summary["grade_error"]))


def main():
    a = parse_args()
    if a.print_serve_args:
        print("\n".join(serve_args(a, port=a.port, gpu_util=a.gpu_util)))
        return 0
    return asyncio.run(run(a))


if __name__ == "__main__":
    raise SystemExit(main())
