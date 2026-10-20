"""Evaluate additional model families without changing the core sweep registry.

Modes retain their actual meaning: direct/off for verified direct-answer controls,
native-low for GPT-OSS low effort, and native for always-reasoning checkpoints.
The standard streaming client, timing, warmups, grader and summaries are reused.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import re
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from sweep import serverstats
from sweep.client import make_client, run_request, to_record
from sweep.run_eval import (DEFAULT_WARMUP, completion_limit, load_items, prompt_tokens,
                            rel, utc_stamp, warmup_messages)
from sweep.summarize_run import summarize

ROOT = Path(__file__).resolve().parent.parent
FAMILIES = {
    "qwen": "qwen", "qwen3": "qwen", "qwen35": "qwen", "qwen3.5": "qwen",
    "ornith": "ornith", "nemotron": "nemotron", "gemma": "gemma", "gemma4": "gemma",
    "mistral": "mistral", "ministral": "mistral", "granite": "granite", "llama": "llama",
    "gptoss": "gptoss", "gpt_oss": "gptoss", "gpt-oss": "gptoss",
    "liquid": "liquid", "lfm2": "liquid", "deepseek": "deepseek", "deepseek_r1": "deepseek",
    "phi": "phi", "phi4": "phi",
}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="immutable local checkpoint path or pinned cached ID")
    ap.add_argument("--checkpoint-key", required=True)
    ap.add_argument("--served-name", help="defaults to checkpoint key")
    ap.add_argument("--family", required=True, choices=tuple(FAMILIES))
    ap.add_argument("--fmt", default="unknown", help="actual on-disk weight format")
    ap.add_argument("--mode", required=True, choices=("direct", "off", "native-low", "low", "native"))
    ap.add_argument("--parser", required=True, help="actual server reasoning parser, or none")
    ap.add_argument("--request-extras", help="publisher-verified extra_body JSON; controls are validated")
    ap.add_argument("--base-url", default=os.environ.get("SWEEP_BASE_URL"))
    ap.add_argument("--server-dir", default=os.environ.get("SWEEP_SERVER_DIR"))
    ap.add_argument("--eval-file", type=Path, default=ROOT / "evals/ece2k7.jsonl")
    ap.add_argument("--warmup-file", type=Path, default=DEFAULT_WARMUP)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--kind", choices=("eval", "smoke"), default="eval")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--answer-cap", type=int, default=2048)
    ap.add_argument("--thinking-cap", type=int, default=4096)
    ap.add_argument("--enforce-thinking-cap", action="store_true",
                    help="send a reasoning budget only after validating this checkpoint/parser combination")
    ap.add_argument("--warmup-max-tokens", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sampling", choices=("greedy", "card"), default="greedy")
    ap.add_argument("--sampling-params", help="required JSON object of verified publisher settings for card")
    ap.add_argument("--deadline-epoch", type=float, default=0)
    a = ap.parse_args(argv)
    a.served_name = a.served_name or a.checkpoint_key
    a.family = FAMILIES[a.family]
    a.mode = "native-low" if a.mode == "low" else a.mode
    if not a.base_url:
        ap.error("--base-url is required")
    if (min(a.concurrency, a.answer_cap, a.thinking_cap, a.warmup_max_tokens) < 1
            or min(a.limit, a.seed) < 0 or not math.isfinite(a.deadline_epoch) or a.deadline_epoch < 0):
        ap.error("invalid concurrency, token limits, seed or deadline")
    if a.limit and a.kind != "smoke":
        ap.error("a question limit requires --kind smoke; eval always means the full set")
    for field in ("checkpoint_key", "served_name", "fmt", "parser"):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", getattr(a, field)):
            ap.error(f"--{field.replace('_', '-')} must be a simple name")
    if a.family == "gptoss" and a.mode != "native-low":
        ap.error("GPT-OSS must use documented native-low effort, not thinking off")
    if a.family in {"liquid", "deepseek", "phi"} and a.mode != "native":
        ap.error(f"{a.family} requires native reasoning; thinking off is unverified")
    if a.family != "gptoss" and a.mode == "native-low":
        ap.error("native-low is reserved for GPT-OSS")
    if a.mode in {"native", "native-low"} and a.parser == "none":
        ap.error("native reasoning requires an explicit reasoning parser")
    try:
        extras = json.loads(a.request_extras) if a.request_extras else None
        if extras is not None and (not isinstance(extras, dict)
                or set(extras) - {"chat_template_kwargs", "reasoning_effort", "thinking_token_budget"}
                or ("chat_template_kwargs" in extras and not isinstance(extras["chat_template_kwargs"], dict))):
            raise ValueError("request extras may contain only template kwargs, reasoning effort and thinking budget")
        a.request_extras, a.description = request_policy(a, extras)
        a.sampling_params = json.loads(a.sampling_params) if a.sampling_params else None
        if a.sampling == "card":
            if (not isinstance(a.sampling_params, dict) or not a.sampling_params
                    or "temperature" not in a.sampling_params):
                raise ValueError("card sampling requires --sampling-params with publisher temperature")
            if (set(a.sampling_params) - {"temperature", "top_p", "top_k", "min_p", "presence_penalty",
                                          "frequency_penalty", "repetition_penalty"}
                    or any(not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v)
                           for v in a.sampling_params.values())):
                raise ValueError("invalid sampling parameters")
        elif a.sampling_params is not None:
            raise ValueError("--sampling-params applies only to card sampling")
        else:
            a.sampling_params = {"temperature": 0.0}
    except (ValueError, TypeError) as exc:
        ap.error(str(exc))
    return a


def request_policy(a, supplied=None):
    """Validate controls independently of model aliases and preserve the mechanism in records."""
    direct = a.mode in {"direct", "off"}
    if supplied is None:
        if direct and a.family in {"qwen", "ornith", "nemotron", "gemma"}:
            extras = {"chat_template_kwargs": {"enable_thinking": False}}
        elif direct and a.family == "granite":
            extras = {"chat_template_kwargs": {"thinking": False}}
        else:
            extras = {}
    else:
        extras = dict(supplied)
    kwargs = extras.get("chat_template_kwargs", {})
    if direct:
        if "thinking_token_budget" in extras or extras.get("reasoning_effort") not in {None, "none"}:
            raise ValueError("direct mode cannot request a reasoning budget or effort")
        if any(kwargs.get(field) is True for field in ("enable_thinking", "thinking")):
            raise ValueError("direct mode cannot enable thinking")
        if a.family in {"qwen", "ornith", "nemotron", "gemma"} and kwargs.get("enable_thinking") is not False:
            raise ValueError("direct mode requires the checkpoint's verified enable_thinking:false control")
        disabled = (any(kwargs.get(field) is False for field in ("enable_thinking", "thinking"))
                    or extras.get("reasoning_effort") == "none")
        mechanism = "off" if disabled else "direct"
        if a.mode == "off" and mechanism != "off" and extras.get("reasoning_effort") != "none":
            raise ValueError("off mode needs an explicit verified disabling control")
        return extras, {"mechanism": mechanism, "budget_tokens": None, "cap_tokens": None,
                        "reasoning_effort": None}
    if any(kwargs.get(field) is False for field in ("enable_thinking", "thinking")):
        raise ValueError("native reasoning cannot disable thinking")
    if "thinking_token_budget" in extras and (not a.enforce_thinking_cap
                                              or extras["thinking_token_budget"] != a.thinking_cap):
        raise ValueError("a reasoning budget requires --enforce-thinking-cap and a matching --thinking-cap")
    if a.enforce_thinking_cap:
        extras["thinking_token_budget"] = a.thinking_cap
    effort = None
    if a.mode == "native-low":
        if extras.get("reasoning_effort", "low") != "low" or kwargs.get("reasoning_effort", "low") != "low":
            raise ValueError("native-low must request low reasoning effort")
        extras["reasoning_effort"] = "low"
        effort = "low"
    return extras, {"mechanism": "native_effort" if effort else "native_reasoning",
                    "budget_tokens": None, "cap_tokens": a.thinking_cap if a.enforce_thinking_cap else None,
                    "reasoning_effort": effort}


async def run(a, *, prompt_token_counter=prompt_tokens):
    fingerprint = hashlib.sha256(a.eval_file.read_bytes()).hexdigest()
    items_all = load_items(a.eval_file)
    items = items_all[:a.limit] if a.limit else items_all
    models = serverstats.get_json(a.base_url.rstrip("/") + "/models")["data"]
    served = next((model for model in models if model["id"] == a.served_name), None)
    if served is None:
        raise ValueError(f"server serves {[model['id'] for model in models]}, not {a.served_name}")
    model_length = served.get("max_model_len") or 16384
    server_dir = Path(a.server_dir).resolve() if a.server_dir else None
    flags_file = server_dir / "serve_args.txt" if server_dir else None
    flags = flags_file.read_text().splitlines() if flags_file and flags_file.exists() else None
    if flags and "--reasoning-parser" in flags:
        position = flags.index("--reasoning-parser") + 1
        if position >= len(flags) or flags[position] != a.parser:
            raise ValueError("manifest reasoning parser disagrees with server launch flags")
    try:
        version = serverstats.get_json(serverstats.root_url(a.base_url) + "/version").get("version")
    except Exception:
        version = None
    config_id = f"{a.checkpoint_key}.{a.mode}.mtp0"
    directory = a.out_root / "runs" / config_id / f"{a.kind}-{utc_stamp()}"
    directory.mkdir(parents=True, exist_ok=False)
    base = {"config_id": config_id, "kind": a.kind, "level": a.mode, **a.description,
            "temperature": a.sampling_params["temperature"], "seed": a.seed, "concurrency": a.concurrency,
            "_limit_tokens": a.description["cap_tokens"]}
    native = a.mode in {"native", "native-low"}
    wanted = a.answer_cap + (a.thinking_cap if native else 0)
    warmup_max = wanted if native else min(a.warmup_max_tokens, wanted)
    warmup = {"n": 0, "max_tokens": warmup_max, "s": 0.0, "errors": 0}
    done = errors = 0
    error_counts = {}
    stop_reason = preflight_error = None
    before = after = {}
    t0 = time.time()

    def expired():
        return bool(a.deadline_epoch and time.time() >= a.deadline_epoch)

    async with make_client(a.base_url) as client:
        async def request(messages, qid, limit):
            context = {**base, "question_id": qid}
            try:
                call = run_request(client, a.served_name, messages, context, max_tokens=limit,
                                   extra_body=a.request_extras, sampling=a.sampling_params, seed=a.seed)
                record = (await asyncio.wait_for(call, max(.001, a.deadline_epoch - time.time()))
                          if a.deadline_epoch else await call)
            except TimeoutError:
                record = to_record(context, {"error": "deadline", "finish_reason": ""}, max_tokens=limit)
            if not record["error"]:
                if record["finish_reason"] != "stop":
                    record["error"] = f"nonterminal_answer: {record['finish_reason']}"
                elif not record["answer_text"].strip():
                    record["error"] = "empty_answer"
                elif (record.get("answer_tokens") or 0) > a.answer_cap:
                    record["error"] = "answer_cap_exceeded"
                elif (a.description["cap_tokens"] is not None
                        and (record.get("reasoning_tokens") or 0) > a.thinking_cap + 2):
                    record["error"] = "thinking_cap_exceeded"
            return record

        with (directory / "records.jsonl").open("w") as output:
            if expired():
                stop_reason = "deadline"
            else:
                warm_start = time.time()
                messages = warmup_messages(a.warmup_file, items_all, a.concurrency)
                results = await asyncio.gather(*(request(message, f"warmup{i}", warmup_max)
                                                 for i, message in enumerate(messages)))
                warmup.update(n=len(messages), s=round(time.time() - warm_start, 3),
                              errors=sum(bool(row["error"]) for row in results))
                if warmup["errors"]:
                    stop_reason = "warmup_failed"
                jobs = []
                if stop_reason is None:
                    for item in items:
                        if expired():
                            stop_reason = "deadline"
                            break
                        try:
                            count = prompt_token_counter(a.base_url, a.served_name, item["messages"], a.request_extras)
                            limit = completion_limit(count, model_length, wanted)
                            if native and limit < wanted:
                                raise ValueError("context cannot fit the requested reasoning and answer caps")
                            jobs.append((item, limit))
                        except Exception as exc:
                            stop_reason, preflight_error = "preflight_failed", str(exc)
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
                        record = await request(item["messages"], item["id"], limit)
                        output.write(json.dumps(record) + "\n")
                        output.flush()
                        done += 1
                        errors += bool(record["error"])
                        if record["error"]:
                            error_counts[record["error"]] = error_counts.get(record["error"], 0) + 1
                        if record["error"] == "deadline":
                            stop_reason = "deadline"
                await asyncio.gather(*(student() for _ in range(a.concurrency)))
                after = serverstats.compact(serverstats.metrics_snapshot(a.base_url))
    t1 = time.time()
    if hashlib.sha256(a.eval_file.read_bytes()).hexdigest() != fingerprint:
        stop_reason = "eval_changed"
    complete = done == len(items) and stop_reason is None
    memory = serverstats.serving_mem(server_dir, t0, t1)
    config, config_source_file = {}, None
    for filename in ("config.json", "params.json"):
        try:
            candidate = json.loads((Path(a.model) / filename).read_text())
        except (OSError, ValueError):
            continue
        if isinstance(candidate, dict):
            config, config_source_file = candidate, filename
            break
    text_config = config.get("text_config") or config
    quantization_source_field = next((field for field in ("quantization_config", "quantization")
                                     if config.get(field) is not None), None)
    runtime = {"engine": "vllm", "vllm_version": version, "python_executable": sys.executable,
               "python_version": sys.version.split()[0], "code_root": str(ROOT),
               "weight_format": a.fmt, "model_dtype": text_config.get("dtype") or text_config.get("torch_dtype"),
               "config_source_file": config_source_file,
               "quantization_source_field": quantization_source_field,
               "quantization_config": config.get(quantization_source_field)}
    meta = {"config_id": config_id, "ckpt_key": a.checkpoint_key, "model": a.family, "family": a.family,
            "fmt": a.fmt, "train": "base", "mode": a.mode, "level": a.mode, **a.description,
            "k": 0, "option": None, "kind": a.kind, "request_extras": a.request_extras,
            "sampling": a.sampling, "sampling_params": a.sampling_params, "seeds": [a.seed], "n_samples": 1,
            "concurrency": a.concurrency, "answer_max_tokens": a.answer_cap, "max_model_len": model_length,
            "requested_thinking_cap_tokens": a.thinking_cap if native else None,
            "thinking_cap_enforced": bool(native and a.enforce_thinking_cap),
            "completion_max_tokens": wanted,
            "answer_cap_enforced": "combined_completion_limit" if native else "max_tokens",
            "eval_file": rel(a.eval_file), "eval_sha256": fingerprint, "eval_sha256_16": fingerprint[:16],
            "n_questions": len(items), "n_eval_questions": len(items_all), "n_requests": len(items),
            "n_done": done, "n_errors": errors, "error_counts": error_counts,
            "complete": complete, "stop_reason": stop_reason,
            "preflight_error": preflight_error, "checkpoint_path": a.model, "served_model_name": a.served_name,
            "reasoning_parser": a.parser, "served_flags": flags, "vllm_version": version, "runtime": runtime,
            "server_dir": str(server_dir) if server_dir else None, "node": socket.gethostname(),
            "job_id": os.environ.get("SLURM_JOB_ID"), "judge": None, "judge_base_url": None,
            "start_utc": datetime.fromtimestamp(t0, timezone.utc).isoformat(),
            "end_utc": datetime.fromtimestamp(t1, timezone.utc).isoformat(),
            "start_epoch": t0, "end_epoch": t1, "wall_s": round(t1 - t0, 3), "warmup": warmup,
            "spec_decode_before": before, "spec_decode_after": after, "mtp_mean_accept_len": None,
            "serving_mem_gib": memory.get("serving_mem_gib"), "mem": memory,
            "additional_model_baseline": True}
    (directory / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    summary = summarize(directory, do_grade=complete)
    print(json.dumps({"run_dir": str(directory), "complete": complete, "n_errors": errors,
                      "score": summary["eval_score"], "p90_total_s": summary["p90_total_s"],
                      "grade_error": summary["grade_error"]}), flush=True)
    return int(not complete or bool(errors) or bool(summary["grade_error"]))


def main():
    return asyncio.run(run(parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
