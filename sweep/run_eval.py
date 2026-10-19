"""Run eval questions against a running sweep server and write one run directory per config id.

  python -m sweep.run_eval --ckpt ornith9b-bf16-base --k 1 --kinds pilot,mtpcheck \
      --levels off,low,medium,high --eval-file evals/placeholder.jsonl
  (--base-url / --server-dir default to $SWEEP_BASE_URL / $SWEEP_SERVER_DIR from sweep/serve_lib.sh)

For each kind (in the order given) and each level, one run:
  1. warm-up: one question per concurrent student, from sweep/warmup.jsonl (outside the eval
     set), at the run's own load and reasoning settings; never recorded
  2. /metrics snapshot (spec-decode counters)
  3. closed loop: --concurrency students (8), each sends its next question when the last one
     finishes; temperature 0 (or --sampling card with --seeds N)
  4. /metrics snapshot, run_meta.json, summary.json (sweep/summarize_run.py)
Output: results/runs/<config_id>/<kind>-<UTC yyyymmddTHHMMSS>/{records.jsonl,run_meta.json,summary.json}

Kinds: eval (all questions), mtpcheck (first 50), pilot (first 30, thinking on with the cap only;
writes results/budgets.json p25/median of the untuned model's thinking length), gate (first 30
at all requested levels, without changing budgets), smoke (first 8).
--limit overrides the count. Options: --option tools (calls sweep.tools.run_with_tools),
cap8k (cap 8,192), bo3 (n=3 at the model card's sampling).
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import importlib
import inspect
import json
import os
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from sweep import reasoning, serverstats
from sweep.client import make_client, run_request, to_record
from sweep.registry import LEVELS, MODELS, OPTIONS, config_id, resolve
from sweep.summarize_run import pct, summarize

ROOT = Path(__file__).resolve().parent.parent
KIND_LIMIT = {"eval": None, "mtpcheck": 50, "pilot": 30, "gate": 30, "smoke": 8}
DEFAULT_EVAL = ROOT / "evals" / "placeholder.jsonl"   # grader's schema (id, messages, grading)
DEFAULT_WARMUP = ROOT / "sweep" / "warmup.jsonl"


def rel(p: Path | str) -> str:
    p = Path(p).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")


def load_items(path: Path) -> list[dict]:
    items = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not items:
        raise ValueError(f"{path}: no questions")
    seen = set()
    for it in items:
        if not isinstance(it.get("id"), str) or not it["id"] or not it.get("messages"):
            raise ValueError(f"{path}: every item needs id and messages")
        if it["id"] in seen:
            raise ValueError(f"{path}: duplicate question id {it['id']!r}")
        seen.add(it["id"])
    return items


def completion_limit(prompt_length: int | None, model_length: int, wanted: int) -> int:
    """Leave room for the chat terminator and reject prompts outside the context window."""
    if prompt_length is None:
        raise ValueError("cannot measure prompt context length via /tokenize")
    room = model_length - prompt_length - 16
    if room < 16:
        raise ValueError(f"prompt uses {prompt_length} tokens of the {model_length}-token context")
    return min(wanted, room)


def warmup_messages(path: Path, items: list[dict], n: int) -> list[list[dict]]:
    """n warm-up conversations, with the eval set's own system prompt. A warm-up question whose
    id or user text is in the eval set is skipped, so warm-up never touches an eval question."""
    qs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    eval_ids = {it["id"] for it in items}
    eval_users = {m["content"] for it in items for m in it["messages"] if m["role"] == "user"}
    qs = [q for q in qs if q["id"] not in eval_ids and q["user"] not in eval_users]
    if not qs:
        raise ValueError(f"{path}: every warm-up question is in the eval set")
    sys_msg = next((m for m in items[0]["messages"] if m["role"] == "system"), None) if items else None
    out = []
    for i in range(n):
        q = qs[i % len(qs)]
        out.append(([sys_msg] if sys_msg else []) + [{"role": "user", "content": q["user"]}])
    return out


def _post_json(url: str, body: dict, timeout: float = 60.0):
    import urllib.request
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def prompt_tokens(base_url: str, model: str, messages: list[dict], extras: dict) -> int | None:
    """Chat-templated prompt length via vLLM /tokenize (template kwargs change the prompt)."""
    body = {"model": model, "messages": messages, "add_generation_prompt": True}
    if reasoning.TEMPLATE_KWARGS_FIELD in extras:
        body["chat_template_kwargs"] = extras[reasoning.TEMPLATE_KWARGS_FIELD]
    try:
        return _post_json(serverstats.root_url(base_url) + "/tokenize", body)["count"]
    except Exception as e:  # noqa: BLE001
        print(f"[run_eval] /tokenize failed: {e}", file=sys.stderr)
        return None


@contextlib.asynccontextmanager
async def tool_session(enabled: bool):
    """(sweep.tools module, MCP session) for the tools option; imported only when needed.
    The session is sweep.tools.MCPToolbox() (servers from sweep/tools/servers.json), shared by
    all concurrent students of the run."""
    if not enabled:
        yield None, None
        return
    tools = importlib.import_module("sweep.tools")
    opener = getattr(tools, "MCPToolbox", None) or getattr(tools, "open_session", None)
    if opener is None:
        yield tools, None
        return
    async with opener() as session:
        yield tools, session


def tool_call_kwargs(fn, max_tokens: int, samp: dict, seed: int, extras: dict) -> tuple[dict, dict]:
    """Split request settings between run_with_tools' keyword arguments and its extra_body."""
    params = inspect.signature(fn).parameters
    kw, body = {}, dict(extras)
    for name, val in {"max_tokens": max_tokens, "seed": seed, **samp}.items():
        (kw if name in params else body)[name] = val
    return kw, body


class Runner:
    def __init__(self, a: argparse.Namespace):
        self.a = a
        self.ck = resolve(a.ckpt)
        self.model = self.ck.model
        self.server_dir = Path(a.server_dir) if a.server_dir else None
        self.server = serverstats.server_info(self.server_dir)
        self.client = make_client(a.base_url)
        self.items_all = load_items(Path(a.eval_file))
        self.eval_sha = hashlib.sha256(Path(a.eval_file).read_bytes()).hexdigest()[:16]
        root = serverstats.root_url(a.base_url)
        models = serverstats.get_json(a.base_url.rstrip("/") + "/models")["data"]
        ids = [m["id"] for m in models]
        if a.ckpt not in ids:
            raise SystemExit(f"server serves {ids}, not {a.ckpt}")
        self.max_model_len = next(m.get("max_model_len") for m in models if m["id"] == a.ckpt) or 16384
        try:
            self.vllm_version = serverstats.get_json(root + "/version").get("version")
        except Exception:  # noqa: BLE001
            self.vllm_version = None
        serve_args = (self.server_dir / "serve_args.txt") if self.server_dir else None
        self.served_flags = serve_args.read_text().splitlines() if serve_args and serve_args.exists() else None

    # -------------------------------------------------------------------------------- one run
    def sampling(self, option: str | None) -> tuple[str, dict, list[int], int]:
        """(name, params, seeds, n) for this run."""
        a = self.a
        if option == "bo3" or a.sampling == "card":
            seeds = list(range(a.seeds if a.seeds else (1 if option == "bo3" else 3)))
            return "card", dict(MODELS[self.model].card_sampling), seeds, 3 if option == "bo3" else 1
        return "greedy", {"temperature": 0.0}, [0], 1

    async def run_one(self, kind: str, level: str) -> Path | None:
        a, model, key = self.a, self.model, self.a.ckpt
        option = a.option
        cap = a.cap or (reasoning.CAP8K if option == "cap8k" and level == "high" else reasoning.DEFAULT_CAP)
        budgets = reasoning.load_budgets(a.budgets)
        try:
            extras = reasoning.request_extras(model, level, budgets, cap)
            desc = reasoning.describe(model, level, budgets, cap)
            limit_tokens = reasoning.budget_tokens(model, level, budgets, cap)
        except KeyError as e:
            print(f"[run_eval] skip {key} {level}: {e}")
            return None
        cid = config_id(key, level, a.k, option)
        n_items = a.limit or KIND_LIMIT[kind]
        items = self.items_all[:n_items] if n_items else list(self.items_all)
        samp_name, samp, seeds, n = self.sampling(option)
        conc = a.concurrency
        run_dir = ROOT / a.results_root / "runs" / cid / f"{kind}-{utc_stamp()}"
        run_dir.mkdir(parents=True, exist_ok=False)
        print(f"== {cid} {kind}: {len(items)} questions x {len(seeds)} seed(s), conc {conc}, "
              f"{samp_name}, extras {json.dumps(extras)} -> {rel(run_dir)}", flush=True)

        def max_tokens_for(msgs) -> tuple[int, int | None]:
            pt = prompt_tokens(a.base_url, key, msgs, extras)
            want = (cap if level != "off" else 0) + a.answer_max
            return completion_limit(pt, self.max_model_len, want), pt

        base = dict(config_id=cid, kind=kind, level=level, **desc,
                    temperature=samp.get("temperature", 0.0), concurrency=conc, _limit_tokens=limit_tokens)
        async with tool_session(option == "tools") as (tools, session):

            async def request(msgs, qid, seed, max_tokens):
                b = dict(base, question_id=qid, seed=seed)
                if tools is None:
                    return await run_request(self.client, key, msgs, b, max_tokens=max_tokens,
                                             extra_body=extras, sampling=samp, seed=seed, n=n)
                kw, body = tool_call_kwargs(tools.run_with_tools, max_tokens, samp, seed, extras)
                t = time.time()
                try:
                    res = await tools.run_with_tools(self.client, key, msgs, body, session, **kw)
                except Exception as e:  # noqa: BLE001
                    res = {"error": f"run_with_tools: {type(e).__name__}: {e}"[:1000]}
                return to_record(b, res, max_tokens=max_tokens, n_samples=n, t_start_epoch=t)

            # 1. warm-up (not recorded)
            t_w = time.time()
            wmsgs = warmup_messages(Path(a.warmup_file), self.items_all, conc)
            wmax = min(a.warmup_max_tokens, cap + a.answer_max)
            wres = await asyncio.gather(*(request(m, f"warmup{i}", seeds[0], wmax) for i, m in enumerate(wmsgs)))
            werr = [r["error"] for r in wres if r["error"]]
            print(f"   warm-up {len(wmsgs)} requests in {time.time() - t_w:.1f} s, {len(werr)} errors"
                  + (f": {werr[0]}" if werr else ""), flush=True)

            # 2-3. measured closed loop
            jobs = []
            for seed in seeds:
                for it in items:
                    mt, pt = max_tokens_for(it["messages"])
                    jobs.append((it, seed, mt))
            q: asyncio.Queue = asyncio.Queue()
            for j in jobs:
                q.put_nowait(j)
            spec_before = serverstats.compact(serverstats.metrics_snapshot(a.base_url))
            t0 = time.time()
            done, errors, stopped = 0, 0, False
            fout = (run_dir / "records.jsonl").open("w")

            async def student():
                nonlocal done, errors, stopped
                while not q.empty():
                    if a.deadline_epoch and time.time() > a.deadline_epoch:
                        stopped = True
                        return
                    it, seed, mt = q.get_nowait()
                    rec = await request(it["messages"], it["id"], seed, mt)
                    rec.pop("_limit_tokens", None)
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    done += 1
                    errors += bool(rec["error"])
                    if a.verbose or rec["error"]:
                        print(f"   [{done}/{len(jobs)}] {it['id']} total={rec['total_s']} "
                              f"think={rec['reasoning_tokens']} ans={rec['answer_tokens']} "
                              f"fin={rec['finish_reason']} {rec['error'][:200]}", flush=True)

            await asyncio.gather(*(student() for _ in range(conc)))
            fout.close()
            t1 = time.time()
        spec_after = serverstats.compact(serverstats.metrics_snapshot(a.base_url))
        sd = serverstats.spec_decode(spec_before, spec_after)
        mem = serverstats.serving_mem(self.server_dir, t0, t1)
        fp4 = serverstats.fp4_kernel_lines(self.server_dir / "vllm_server.log") if self.server_dir else []
        meta = {
            "config_id": cid, "ckpt_key": key, "model": model, "fmt": self.ck.fmt, "train": self.ck.train,
            "level": level, "k": a.k, "option": option, "kind": kind, **desc,
            "limit_tokens_sent": limit_tokens, "request_extras": extras,
            "sampling": samp_name, "sampling_params": samp, "seeds": seeds, "n_samples": n,
            "concurrency": conc, "answer_max_tokens": a.answer_max, "max_model_len": self.max_model_len,
            "eval_file": rel(a.eval_file),
            "judge": a.judge, "judge_base_url": a.judge_base_url,
            "eval_sha256_16": self.eval_sha, "n_questions": len(items), "n_requests": len(jobs),
            "n_done": done, "n_errors": errors, "complete": done == len(jobs) and not stopped,
            "checkpoint_path": self.ck.path, "served_flags": self.served_flags,
            "server_dir": rel(self.server_dir) if self.server_dir else None,
            "server_startup_s": round(self.server["t_ready"] - self.server["t_launch"], 1) if self.server.get("t_ready") else None,
            "vllm_version": self.vllm_version, "node": socket.gethostname(),
            "job_id": os.environ.get("SLURM_JOB_ID"), "budgets_file": str(a.budgets),
            "start_utc": datetime.fromtimestamp(t0, timezone.utc).isoformat(timespec="seconds"),
            "end_utc": datetime.fromtimestamp(t1, timezone.utc).isoformat(timespec="seconds"),
            "start_epoch": round(t0, 3), "end_epoch": round(t1, 3), "wall_s": round(t1 - t0, 1),
            "warmup": {"n": len(wmsgs), "max_tokens": wmax, "s": round(t0 - t_w, 1), "errors": len(werr)},
            "spec_decode_before": spec_before, "spec_decode_after": spec_after,
            "spec_decode_delta": sd["delta"], "mtp_mean_accept_len": sd["mtp_mean_accept_len"],
            "mtp_draft_accept_rate": sd["mtp_draft_accept_rate"],
            "mtp_accept_rate_per_pos": sd["mtp_accept_rate_per_pos"],
            "serving_mem_gib": mem.get("serving_mem_gib"), "mem": mem,
            "fp4_kernel_line": fp4[0] if fp4 else None, "fp4_kernel_lines": fp4,
        }
        (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=1))
        s = summarize(run_dir, do_grade=not a.no_grade)
        print(f"   done {done}/{len(jobs)} in {t1 - t0:.0f} s, {errors} errors | p90 total {s['p90_total_s']} s, "
              f"think mean {s['think_mean']}, cap hits {s['cap_hit_rate']}, accept len {s['mtp_mean_accept_len']}, "
              f"mem {s['serving_mem_gib']} GiB, score {s['eval_score']}", flush=True)
        if kind == "pilot":
            self.write_budgets(run_dir)
        return run_dir

    def write_budgets(self, run_dir: Path) -> None:
        a, model = self.a, self.model
        if MODELS[model].mechanism != "budget":
            print(f"   pilot: {model} uses native effort levels; budgets.json unchanged")
            return
        if (self.ck.train != "base" or self.ck.fmt != MODELS[model].base_fmt or self.ck.suffix) and not a.force_budgets:
            print(f"   pilot: {a.ckpt} is not the untuned model; budgets.json unchanged (--force-budgets to override)")
            return
        meta = json.loads((run_dir / "run_meta.json").read_text())
        if not meta.get("complete") or meta.get("n_errors"):
            print("   pilot: incomplete or failed run; budgets.json unchanged")
            return
        p = Path(a.budgets)
        budgets = json.loads(p.read_text()) if p.exists() else {}
        if model in budgets and not a.force_budgets:
            print(f"   pilot: {model} already calibrated; budgets.json unchanged (--force-budgets to override)")
            return
        recs = [json.loads(line) for line in (run_dir / "records.jsonl").read_text().splitlines() if line.strip()]
        think = [r["reasoning_tokens"] for r in recs if not r["error"] and r["reasoning_tokens"] is not None]
        if len(think) < 5:
            print(f"   pilot: only {len(think)} usable answers; budgets.json unchanged")
            return
        old = budgets.get(model)
        budgets[model] = {
            "p25": int(round(pct(think, 25))), "median": int(round(pct(think, 50))),
            "source_run": rel(run_dir), "n": len(think),
            "mean": round(sum(think) / len(think), 1), "cap_hits": sum(r["hit_cap"] for r in recs if not r["error"]),
            "ckpt_key": a.ckpt, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(budgets, indent=1))
        print(f"   pilot: budgets[{model}] = p25 {budgets[model]['p25']}, median {budgets[model]['median']}"
              + (f" (was p25 {old['p25']}, median {old['median']})" if old else ""), flush=True)


async def amain(a: argparse.Namespace) -> int:
    r = Runner(a)
    made = []
    failed = False
    for kind in a.kinds:
        levels = ["high"] if kind == "pilot" else a.levels
        for level in levels:
            if a.deadline_epoch and time.time() > a.deadline_epoch:
                print("[run_eval] deadline reached; stopping")
                return 1
            d = await r.run_one(kind, level)
            if d:
                made.append(rel(d))
                meta = json.loads((d / "run_meta.json").read_text())
                failed |= not meta.get("complete") or bool(meta.get("n_errors"))
            else:
                failed = True
    print("== runs:\n" + "\n".join(made))
    return int(failed)


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default=os.environ.get("SWEEP_BASE_URL"))
    ap.add_argument("--server-dir", default=os.environ.get("SWEEP_SERVER_DIR"))
    ap.add_argument("--ckpt", help="checkpoint key (default: server.json's)")
    ap.add_argument("--k", type=int, help="MTP depth the server runs (default: server.json's)")
    ap.add_argument("--kinds", default="eval", help="comma list of eval|mtpcheck|pilot|gate|smoke, run in order")
    ap.add_argument("--levels", default=",".join(LEVELS))
    ap.add_argument("--option", choices=OPTIONS)
    ap.add_argument("--eval-file", default=str(DEFAULT_EVAL))
    ap.add_argument("--warmup-file", default=str(DEFAULT_WARMUP))
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--sampling", choices=("greedy", "card"), default="greedy")
    ap.add_argument("--seeds", type=int, default=0, help="card sampling: seeds 0..N-1 (default 3)")
    ap.add_argument("--limit", type=int, default=0, help="questions per run (default per kind)")
    ap.add_argument("--cap", type=int, default=0, help="thinking cap (default 4096; 8192 with cap8k)")
    ap.add_argument("--answer-max", type=int, default=2048, help="max_tokens = cap + this")
    ap.add_argument("--warmup-max-tokens", type=int, default=1024)
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--budgets", default=str(reasoning.BUDGETS_PATH))
    ap.add_argument("--deadline-epoch", type=float, default=0)
    ap.add_argument("--no-grade", action="store_true")
    ap.add_argument("--judge", help="fixed judge model for every run (grading happens after timing)")
    ap.add_argument("--judge-base-url", help="OpenAI-compatible endpoint for the fixed judge")
    ap.add_argument("--force-budgets", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    info = serverstats.server_info(a.server_dir)
    a.ckpt = a.ckpt or info.get("ckpt_key")
    a.k = a.k if a.k is not None else info.get("k")
    a.base_url = a.base_url or info.get("base_url")
    if not (a.ckpt and a.k is not None and a.base_url):
        ap.error("need --ckpt, --k and --base-url (or --server-dir with server.json)")
    a.kinds = [k for k in a.kinds.split(",") if k]
    a.levels = [lv for lv in a.levels.split(",") if lv]
    bad = [k for k in a.kinds if k not in KIND_LIMIT] + [lv for lv in a.levels if lv not in LEVELS]
    if bad:
        ap.error(f"unknown kinds/levels {bad}")
    if not a.kinds or not a.levels:
        ap.error("kinds and levels must be nonempty")
    if a.concurrency < 1 or min(a.limit, a.cap, a.seeds) < 0 or min(a.answer_max, a.warmup_max_tokens) < 1:
        ap.error("concurrency and token limits must be positive; limit, cap and seeds must be nonnegative")
    try:
        config_id(a.ckpt, a.levels[0], a.k, a.option)
    except ValueError as e:
        ap.error(str(e))
    if a.option and resolve(a.ckpt).model != "ornith9b":
        ap.error("serving push options apply only to Ornith-9B")
    if bool(a.judge_base_url) != bool(a.judge):
        ap.error("--judge and --judge-base-url go together")
    if info and (info.get("ckpt_key") != a.ckpt or info.get("k") != a.k):
        ap.error("checkpoint/MTP depth disagree with server.json")
    if a.option == "tools" and info and not info.get("tools"):
        ap.error("option tools requires a server started with tool-calling flags")
    return a


def main() -> None:
    sys.exit(asyncio.run(amain(parse_args())))


if __name__ == "__main__":
    main()
