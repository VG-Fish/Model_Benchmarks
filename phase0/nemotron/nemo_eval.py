"""Eval runs for nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB against a running nightly-vLLM server.

sweep/run_eval.py needs the model in sweep/registry.py (not ours to edit), so this is a thin copy of
its run loop for one model, reusing the harness pieces unchanged: sweep.client (streaming request ->
contract record), sweep.serverstats (spec-decode counters, serving memory), sweep.summarize_run
(summary.json + grading) and run_eval's warm-up / prompt-length helpers. Runs on the login-node
container side: `./ctr python -m phase0.nemotron.nemo_eval ...` (the client needs no nightly vLLM).

  python -m phase0.nemotron.nemo_eval --spec dfl0 --levels off,medium,high --conc 8 --kind eval
Output: results/runs/nemo74b-iq2-base.<level>.<spec>/<kind>-<UTC stamp>/{records.jsonl,run_meta.json,summary.json}

Reasoning levels (model card + chat_template.jinja; there is no reasoning_effort variable):
  off     chat_template_kwargs {enable_thinking: false}                            mechanism off
  low     {enable_thinking: true, medium_effort: <--low-effort>} + thinking_token_budget = --low-budget
                                                                                   mechanism budget
  medium  {enable_thinking: true, medium_effort: true}  (template appends "{reasoning effort: efficient}"
          to the last user turn) + thinking_token_budget = cap                     mechanism effort
  high    {enable_thinking: true}  (the model's default) + thinking_token_budget = cap   mechanism effort
--no-cap leaves thinking_token_budget out (to test whether the budget field itself changes anything).
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from sweep import serverstats
from sweep.client import CAP_TOL, make_client, run_request
from sweep.run_eval import _post_json, load_items, prompt_tokens, rel, utc_stamp, warmup_messages
from sweep.summarize_run import summarize

ROOT = Path(__file__).resolve().parents[2]
CKPT = "nemo74b-iq2-base"
MODEL_ID = "nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB"
KIND_LIMIT = {"eval": None, "mtpcheck": 50, "pilot": 30, "smoke": 8}
CARD_SAMPLING = {"temperature": 1.0, "top_p": 0.95}


def count_tokens(base_url: str, text: str) -> int | None:
    try:
        return _post_json(serverstats.root_url(base_url) + "/tokenize",
                          {"model": CKPT, "prompt": text, "add_special_tokens": False})["count"]
    except Exception as e:  # noqa: BLE001
        print(f"[nemo_eval] /tokenize failed: {e}", file=sys.stderr)
        return None


async def fix_reasoning_count(base_url: str, rec: dict, limit_tokens: int | None) -> dict:
    """This vLLM nightly leaves usage.completion_tokens_details.reasoning_tokens at 0 even when the
    ultra_v3 parser streams reasoning (seen in job 841's probe). Recount the thinking with /tokenize on
    the reasoning text; answer_tokens = completion - thinking; hit_cap/hit_budget follow."""
    if not rec.get("reasoning_text") or rec.get("reasoning_tokens"):
        return rec
    n = await asyncio.to_thread(count_tokens, base_url, rec["reasoning_text"])
    if n is None:
        return rec
    completion = (rec.get("answer_tokens") or 0) + (rec.get("reasoning_tokens") or 0)
    rec["reasoning_tokens"] = n
    rec["answer_tokens"] = max(0, completion - n)
    rec["reasoning_tokens_source"] = "tokenize(reasoning_text)"
    cap = rec.get("cap_tokens")
    rec["hit_cap"] = bool(cap) and n >= cap - CAP_TOL
    rec["hit_budget"] = bool(limit_tokens) and n >= limit_tokens - CAP_TOL
    return rec


def level_extras(level: str, cap: int | None, low_budget: int | None, low_effort: bool) -> tuple[dict, dict]:
    """(extra_body, record fields mechanism/budget_tokens/cap_tokens) for one level."""
    if level == "off":
        return {"chat_template_kwargs": {"enable_thinking": False}}, \
            {"mechanism": "off", "budget_tokens": None, "cap_tokens": None}
    ctk = {"enable_thinking": True}
    if level == "medium" or (level == "low" and low_effort):
        ctk["medium_effort"] = True
    body: dict = {"chat_template_kwargs": ctk}
    if level == "low":
        if not low_budget:
            raise SystemExit("level low needs --low-budget")
        limit = min(low_budget, cap) if cap else low_budget
        body["thinking_token_budget"] = limit
        return body, {"mechanism": "budget", "budget_tokens": limit, "cap_tokens": cap}
    if cap:
        body["thinking_token_budget"] = cap
    return body, {"mechanism": "effort", "budget_tokens": None, "cap_tokens": cap}


async def run_one(a, client, items_all, eval_sha, max_model_len, vllm_version, served_flags,
                  level: str) -> Path:
    cap = None if a.no_cap else a.cap
    extras, desc = level_extras(level, cap, a.low_budget, a.low_effort)
    cid = f"{CKPT}.{level}.{a.spec}" + (f".{a.option}" if a.option else "")
    n_items = a.limit or KIND_LIMIT[a.kind]
    items = items_all[:n_items] if n_items else list(items_all)
    samp = dict(CARD_SAMPLING) if a.sampling == "card" else {"temperature": 0.0}
    conc = a.conc
    run_dir = ROOT / a.results_root / "runs" / cid / f"{a.kind}-{utc_stamp()}"
    run_dir.mkdir(parents=True, exist_ok=False)
    print(f"== {cid} {a.kind}: {len(items)} q, conc {conc}, {a.sampling}, extras {json.dumps(extras)} -> {rel(run_dir)}",
          flush=True)
    limit_tokens = desc["budget_tokens"] or desc["cap_tokens"]
    base = dict(config_id=cid, kind=a.kind, level=level, **desc, temperature=samp["temperature"],
                concurrency=conc, _limit_tokens=limit_tokens)
    think_max = (desc["budget_tokens"] or cap or a.cap) if level != "off" else 0

    def max_tokens_for(msgs) -> int:
        pt = prompt_tokens(a.base_url, CKPT, msgs, extras)
        room = max_model_len - (pt or 0) - 16
        return max(16, min(think_max + a.answer_max, room))

    async def request(msgs, qid, max_tokens):
        b = dict(base, question_id=qid, seed=0)
        rec = await run_request(client, CKPT, msgs, b, max_tokens=max_tokens, extra_body=extras,
                                sampling=samp, seed=0)
        return await fix_reasoning_count(a.base_url, rec, limit_tokens)

    t_w = time.time()
    wmsgs = warmup_messages(Path(a.warmup_file), items_all, conc)
    wmax = min(1024, think_max + a.answer_max)
    wres = await asyncio.gather(*(request(m, f"warmup{i}", wmax) for i, m in enumerate(wmsgs)))
    werr = [r["error"] for r in wres if r["error"]]
    print(f"   warm-up {len(wmsgs)} in {time.time() - t_w:.1f} s, {len(werr)} errors" + (f": {werr[0]}" if werr else ""),
          flush=True)

    q: asyncio.Queue = asyncio.Queue()
    for it in items:
        q.put_nowait((it, max_tokens_for(it["messages"])))
    n_jobs = q.qsize()
    before = serverstats.metrics_snapshot(a.base_url)
    spec_before = serverstats.compact(before)
    t0 = time.time()
    done = errors = 0
    stopped = False
    fout = (run_dir / "records.jsonl").open("w")

    async def student():
        nonlocal done, errors, stopped
        while not q.empty():
            if a.deadline_epoch and time.time() > a.deadline_epoch:
                stopped = True
                return
            it, mt = q.get_nowait()
            rec = await request(it["messages"], it["id"], mt)
            rec.pop("_limit_tokens", None)
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            done += 1
            errors += bool(rec["error"])
            if a.verbose or rec["error"]:
                print(f"   [{done}/{n_jobs}] {it['id']} total={rec['total_s']} think={rec['reasoning_tokens']} "
                      f"ans={rec['answer_tokens']} fin={rec['finish_reason']} {rec['error'][:200]}", flush=True)

    await asyncio.gather(*(student() for _ in range(conc)))
    fout.close()
    t1 = time.time()
    after = serverstats.metrics_snapshot(a.base_url)
    spec_after = serverstats.compact(after)
    sd = serverstats.spec_decode(spec_before, spec_after)
    gen = serverstats.counter(after, "vllm:generation_tokens") - serverstats.counter(before, "vllm:generation_tokens")
    mem = serverstats.serving_mem(a.server_dir, t0, t1) if a.server_dir else {}
    server = serverstats.server_info(a.server_dir) if a.server_dir else {}
    meta = {
        "config_id": cid, "ckpt_key": CKPT, "model": "nemo74b", "fmt": "iq2", "train": "base",
        # "k" is the MTP depth: always 0 here (no MTP; the drafter is DFlash, depth in dflash_k). Keeping
        # it 0 also keeps `sweep.mtp_check --all` (which parses mtp<k> config ids) away from these runs.
        "hf_id": MODEL_ID, "level": level, "spec": a.spec, "spec_method": "dflash" if a.spec != "dfl0" else None,
        "dflash_k": int(a.spec[3:]) if a.spec.startswith("dfl") and a.spec[3:].isdigit() else None,
        "k": 0, "option": a.option, "kind": a.kind, **desc,
        "limit_tokens_sent": limit_tokens, "request_extras": extras, "low_effort": a.low_effort,
        "sampling": a.sampling, "sampling_params": samp, "seeds": [0], "n_samples": 1,
        "concurrency": conc, "answer_max_tokens": a.answer_max, "max_model_len": max_model_len,
        "eval_file": rel(a.eval_file), "eval_sha256_16": eval_sha, "n_questions": len(items),
        "n_requests": n_jobs, "n_done": done, "n_errors": errors, "complete": done == n_jobs and not stopped,
        "checkpoint_path": MODEL_ID, "served_flags": served_flags,
        "server_dir": rel(a.server_dir) if a.server_dir else None,
        "server_startup_s": round(server["t_ready"] - server["t_launch"], 1) if server.get("t_ready") else None,
        "runtime": "vllm nightly (./ctr-nightly)", "vllm_version": vllm_version,
        "node": socket.gethostname(), "job_id": os.environ.get("SLURM_JOB_ID"),
        "start_utc": datetime.fromtimestamp(t0, timezone.utc).isoformat(timespec="seconds"),
        "end_utc": datetime.fromtimestamp(t1, timezone.utc).isoformat(timespec="seconds"),
        "start_epoch": round(t0, 3), "end_epoch": round(t1, 3), "wall_s": round(t1 - t0, 1),
        "generation_tokens": gen, "gen_tok_s_total": round(gen / max(t1 - t0, 1e-6), 2),
        "warmup": {"n": len(wmsgs), "max_tokens": wmax, "s": round(t0 - t_w, 1), "errors": len(werr)},
        "spec_decode_before": spec_before, "spec_decode_after": spec_after,
        "spec_decode_delta": sd["delta"], "mtp_mean_accept_len": sd["mtp_mean_accept_len"],
        "mtp_draft_accept_rate": sd["mtp_draft_accept_rate"],
        "mtp_accept_rate_per_pos": sd["mtp_accept_rate_per_pos"],
        "serving_mem_gib": mem.get("serving_mem_gib"), "mem": mem,
    }
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=1))
    s = summarize(run_dir, do_grade=not a.no_grade)
    print(f"   done {done}/{n_jobs} in {t1 - t0:.0f} s, {errors} err | p50/p90 total {s['p50_total_s']}/{s['p90_total_s']} s, "
          f"think mean {s['think_mean']} p90 {s['think_p90']}, cap hits {s['cap_hit_rate']}, accept {s['mtp_mean_accept_len']}, "
          f"gen {meta['gen_tok_s_total']} tok/s, mem {s['serving_mem_gib']} GiB, score {s['eval_score']}", flush=True)
    return run_dir


async def amain(a) -> int:
    client = make_client(a.base_url)
    items_all = load_items(Path(a.eval_file))
    eval_sha = hashlib.sha256(Path(a.eval_file).read_bytes()).hexdigest()[:16]
    models = serverstats.get_json(a.base_url.rstrip("/") + "/models")["data"]
    m = next((x for x in models if x["id"] == CKPT), None)
    if m is None:
        raise SystemExit(f"server serves {[x['id'] for x in models]}, not {CKPT}")
    try:
        vv = serverstats.get_json(serverstats.root_url(a.base_url) + "/version").get("version")
    except Exception:  # noqa: BLE001
        vv = None
    sa = Path(a.server_dir) / "serve_args.txt" if a.server_dir else None
    flags = sa.read_text().splitlines() if sa and sa.exists() else None
    made = []
    for level in a.levels:
        if a.deadline_epoch and time.time() > a.deadline_epoch:
            print("[nemo_eval] deadline reached")
            break
        made.append(rel(await run_one(a, client, items_all, eval_sha, m.get("max_model_len") or 16384, vv, flags, level)))
    print("== runs:\n" + "\n".join(made))
    return 0


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default=os.environ.get("SWEEP_BASE_URL"))
    ap.add_argument("--server-dir", default=os.environ.get("SWEEP_SERVER_DIR"))
    ap.add_argument("--spec", required=True, help="dfl0 (no drafter) or dfl<k>; goes into the config id")
    ap.add_argument("--option", default=None, help="config-id option suffix (e.g. tools)")
    ap.add_argument("--kind", default="eval", choices=sorted(KIND_LIMIT))
    ap.add_argument("--levels", default="off,medium,high")
    ap.add_argument("--conc", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cap", type=int, default=4096)
    ap.add_argument("--no-cap", action="store_true")
    ap.add_argument("--low-budget", type=int, default=0)
    ap.add_argument("--low-effort", action="store_true", help="low = medium_effort + budget (default full + budget)")
    ap.add_argument("--answer-max", type=int, default=2048)
    ap.add_argument("--sampling", choices=("greedy", "card"), default="greedy")
    ap.add_argument("--eval-file", default=str(ROOT / "evals" / "placeholder.jsonl"))
    ap.add_argument("--warmup-file", default=str(ROOT / "sweep" / "warmup.jsonl"))
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--deadline-epoch", type=float, default=0)
    ap.add_argument("--no-grade", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    a.levels = [x for x in a.levels.split(",") if x]
    if not a.base_url:
        raise SystemExit("--base-url (or $SWEEP_BASE_URL) is required")
    sys.exit(asyncio.run(amain(a)))


if __name__ == "__main__":
    main()
