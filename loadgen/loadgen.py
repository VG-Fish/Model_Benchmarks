"""Task 1: shared benchmark client for the AI-TA inference team.

One client, any OpenAI-compatible endpoint (vLLM, TensorRT-LLM trtllm-serve,
or a mock for client-side validation). Implements what the task plan asks for:

  1. ~500 total queries with ADJUSTABLE CONCURRENCY and ARRIVAL RATE
  2. the team brief's workload matrix: 2K / 4K / 8K input contexts
     at concurrency 1 / 4 / 8
  3. one shared results format (CSV schema below) for both engine owners
  4. per-request: TTFT, total latency, output tokens, decode tok/s, errors

Load modes, because they answer different questions:
  closed  fixed concurrency C: C students, each sends the next question only
          after the previous finishes. Measures best-case service capability.
  open    Poisson arrivals at R req/s regardless of completions. Measures real
          queueing: this is the mode where "waiting time begins to rise
          sharply" becomes visible, which is what Task 1 asks us to find.
  both    closed matrix first, then open cells whose rates are --rate-frac
          multiples of the req/s each workload sustained at the highest
          closed concurrency. Models of very different speeds then all get
          probed below and above their own capacity.

CSV schema (shared results format; the first 12 columns are the agreed ones,
the rest are appended so older readers keep working):
  run_id, engine, mode, workload, target_conc, arrival_rate,
  ctx_tokens_est, ttft_s, total_s, out_tokens, decode_tok_s, error,
  model, thinking, max_tokens, prompt_tokens, ttfa_s, reasoning_tokens,
  tpot_ms, finish_reason, rate_frac, t_send_epoch

  ttft_s    first streamed token of any kind (reasoning or answer)
  ttfa_s    first ANSWER token: what a student waits for when thinking is
            hidden; equals ttft_s when thinking is off
  out_tokens / prompt_tokens  exact server counts from usage (stream_options
            include_usage); out_tokens falls back to streamed-chunk count
  decode_tok_s  (out_tokens - 1) / (total_s - ttft_s), per request

Fairness choices (all overridable):
  * every prompt is unique (shuffled lab-manual excerpts), so prefix caching
    cannot make TTFT look better than a real RAG request would see
  * context length is calibrated to the endpoint's own tokenizer through
    /tokenize when the server offers it (vLLM does), so "ctx8k" is ~8192
    prompt tokens for every model, not 8192 * 4 characters
  * --thinking off|on sets chat_template_kwargs.enable_thinking (Qwen3.x,
    Gemma 4); --ignore-eos makes every answer exactly --max-tokens long

Usage examples:
  python loadgen.py --base-url http://localhost:8000/v1 --engine vllm \
      --mode closed --conc 1 4 8 --per-cell 18
  python loadgen.py --base-url http://localhost:8000/v1 --engine vllm \
      --mode open --rate 0.5 1 2 4 --duration 60
  python loadgen.py --base-url http://localhost:8000/v1 --engine vllm \
      --mode both --per-cell 20 --rate-frac 0.5 1 1.5 2 --arrivals 25 \
      --thinking off --ignore-eos --max-tokens 128
"""
import argparse
import asyncio
import csv
import json
import os
import random
import time
import urllib.request
import uuid

from openai import AsyncOpenAI

# ---------------------------------------------------------------- workloads
QUESTIONS = [
    "Why is my DMM reading 0 mA even though I think I wired it correctly?",
    "My measured Vout is 1.56 V but the manual expects 3.44 V. What should I check first?",
    "What does the current limit setting on the power supply actually do?",
    "Explain what KVL means for the loop in this circuit without giving the answer.",
    "Which DMM port should the red probe be in for current measurement?",
    "Just tell me the final answer for step 4.",
]

# Synthetic RAG context: lab-manual excerpts, shuffled per request so no two
# prompts share a long prefix.
EXCERPTS = [
    "Manual excerpt: Place R1 = 1.0 kOhm between the supply rail and node A. "
    "Place R2 = 2.2 kOhm between node A and ground. Vout is measured at node A "
    "relative to ground with the DMM in DC voltage mode sharing a common ground. ",
    "Manual excerpt: To measure current, break the circuit and insert the DMM in "
    "series. Move the red lead to the mA jack; the black lead stays in COM. Never "
    "connect the DMM across a voltage source while it is in current mode. ",
    "Manual excerpt: Set the bench supply to 5.00 V and the current limit to "
    "50 mA before connecting the breadboard. If the CC indicator lights, the "
    "supply is limiting current and the output voltage will drop. ",
    "Manual excerpt: Step 3. Record the voltage across each resistor and verify "
    "that the sum of the voltage drops around the loop equals the source voltage "
    "within the tolerance of your measurements. ",
    "Manual excerpt: Step 4. Replace R2 with the 4.7 kOhm resistor and predict "
    "the new node voltage before measuring it. Write the prediction in your lab "
    "notebook and compare it with the measured value. ",
    "Manual excerpt: Resistor color bands: brown-black-red is 1.0 kOhm, "
    "red-red-red is 2.2 kOhm, yellow-violet-red is 4.7 kOhm. The fourth band "
    "gives tolerance: gold is 5 percent, silver is 10 percent. ",
    "Manual excerpt: The breadboard power rails are split at the middle on some "
    "boards. Use a jumper to connect the left and right halves of each rail, or "
    "parts on one side will float. ",
    "Manual excerpt: If a reading looks wrong, first check that the DMM range is "
    "correct, the leads are in the right jacks, the fuse is intact, and every "
    "component lead is seated in a different row of the breadboard. ",
]

WORKLOADS = {"ctx2k": 2048, "ctx4k": 4096, "ctx8k": 8192}   # per team brief
CHARS_PER_TOKEN = {}   # workload -> calibrated ratio for this endpoint
_next_q = 0            # questions cycle in order, so every model sees the same sequence


def approx_tokens(s: str, wl: str | None = None) -> int:
    return max(1, int(len(s) / CHARS_PER_TOKEN.get(wl, 4.0)))


def make_prompt(n_chars: int, q: str) -> str:
    """Question + synthetic RAG context of n_chars, mirroring the Intelligence
    team's context-packet shape."""
    parts, size = [], 0
    while size < n_chars:
        e = random.choice(EXCERPTS)
        parts.append(e)
        size += len(e)
    pad = "".join(parts)[:n_chars]
    return (f"You are a lab TA. Use ONLY this lab manual context:\n{pad}\n\n"
            f"Student question: {q}\nGuide with a hint, never the final answer.")


def build_prompt(wl: str) -> str:
    global _next_q
    q = QUESTIONS[_next_q % len(QUESTIONS)]
    _next_q += 1
    return make_prompt(int(WORKLOADS[wl] * CHARS_PER_TOKEN.get(wl, 4.0)), q)


def count_tokens(base_url, model, prompt, chat_kwargs):
    """Exact chat-templated prompt length via vLLM's /tokenize, or None."""
    root = base_url.rstrip("/").removesuffix("/v1")
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "add_generation_prompt": True}
    if chat_kwargs:
        body["chat_template_kwargs"] = chat_kwargs
    req = urllib.request.Request(root + "/tokenize", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.load(r)["count"]
    except Exception:  # noqa: BLE001 - endpoint without /tokenize
        return None


def calibrate(base_url, model, workloads, chat_kwargs):
    """Scale the context so the full prompt hits the target token count."""
    for wl in workloads:
        target = WORKLOADS[wl]
        ratio = 4.0
        for _ in range(4):
            # mean over a few random excerpt mixes, since each request's mix differs
            ns = [count_tokens(base_url, model, make_prompt(int(target * ratio), q), chat_kwargs)
                  for q in QUESTIONS[:3]]
            if None in ns:
                print("[calibrate] no /tokenize endpoint; using ~4 chars/token")
                return
            n = sum(ns) / len(ns)
            if abs(n - target) <= max(16, 0.005 * target):
                break
            ratio *= target / n
        CHARS_PER_TOKEN[wl] = ratio
        print(f"[calibrate] {wl}: {ratio:.2f} chars/token -> {n:.0f} prompt tokens (mean of 3)")


# ---------------------------------------------------------------- one request
def _delta_reasoning(d):
    extra = getattr(d, "model_extra", None) or {}
    return (getattr(d, "reasoning_content", None) or getattr(d, "reasoning", None)
            or extra.get("reasoning_content") or extra.get("reasoning"))


async def one(client, model, prompt, max_tokens, extra_body, temperature):
    t0 = time.perf_counter()
    ttft = ttfa = None
    n_chunks = n_reason = 0
    usage, finish = None, ""
    stream = await client.chat.completions.create(
        model=model, stream=True, max_tokens=max_tokens, temperature=temperature,
        messages=[{"role": "user", "content": prompt}],
        stream_options={"include_usage": True}, extra_body=extra_body)
    async for ch in stream:
        if getattr(ch, "usage", None):
            usage = ch.usage
        if not ch.choices:
            continue
        c0 = ch.choices[0]
        r, c = _delta_reasoning(c0.delta), c0.delta.content
        if r or c:
            now = time.perf_counter() - t0
            if ttft is None:
                ttft = now
            if c and ttfa is None:
                ttfa = now
            n_chunks += 1
            n_reason += bool(r)
        if c0.finish_reason:
            finish = c0.finish_reason
    total = time.perf_counter() - t0
    out = getattr(usage, "completion_tokens", None) or n_chunks
    details = getattr(usage, "completion_tokens_details", None)
    reasoning = getattr(details, "reasoning_tokens", None) or n_reason
    return dict(ttft=ttft, ttfa=ttfa, total=total, out=out, reasoning=reasoning,
                prompt_tokens=getattr(usage, "prompt_tokens", ""), finish=finish)


FIELDS = ["run_id", "engine", "mode", "workload", "target_conc", "arrival_rate",
          "ctx_tokens_est", "ttft_s", "total_s", "out_tokens", "decode_tok_s",
          "error", "model", "thinking", "max_tokens", "prompt_tokens", "ttfa_s",
          "reasoning_tokens", "tpot_ms", "finish_reason", "rate_frac",
          "t_send_epoch"]


def writer_for(path):
    new = not os.path.exists(path)
    f = open(path, "a", newline="")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new:
        w.writeheader()
    return f, w


async def record(w, f, lock, base, res=None, err=""):
    row = dict(base, error=err)
    if res:
        ttft, total, toks = res["ttft"] or 0, res["total"], res["out"]
        dec_t = total - ttft
        row.update(ttft_s=round(ttft, 4), total_s=round(total, 4), out_tokens=toks,
                   decode_tok_s=round((toks - 1) / dec_t, 2) if toks > 1 and dec_t > 0 else 0,
                   tpot_ms=round(1000 * dec_t / (toks - 1), 2) if toks > 1 else "",
                   ttfa_s=round(res["ttfa"], 4) if res["ttfa"] is not None else "",
                   reasoning_tokens=res["reasoning"], prompt_tokens=res["prompt_tokens"],
                   finish_reason=res["finish"])
        if res["ttft"] is None:
            row["error"] = err or "no_tokens"
    else:
        row.update(ttft_s=0, total_s=0, out_tokens=0, decode_tok_s=0)
    async with lock:
        w.writerow(row); f.flush()      # incremental: Slurm-timeout safe


class Bench:
    def __init__(self, args, client, w, f):
        self.a, self.client, self.w, self.f = args, client, w, f
        self.lock = asyncio.Lock()
        extra = {}
        if args.thinking != "server":
            extra["chat_template_kwargs"] = {"enable_thinking": args.thinking == "on"}
        if args.ignore_eos:
            extra["ignore_eos"] = True
        self.extra = extra

    async def job(self, base, wl):
        prompt = build_prompt(wl)
        b = dict(base, ctx_tokens_est=approx_tokens(prompt, wl), t_send_epoch=round(time.time(), 3))
        try:
            res = await one(self.client, self.a.model, prompt, self.a.max_tokens,
                            self.extra, self.a.temperature)
            await record(self.w, self.f, self.lock, b, res)
            return res
        except Exception as e:  # noqa: BLE001 - every failure is a data point
            await record(self.w, self.f, self.lock, b, None, type(e).__name__)
            return None

    # ------------------------------------------------------------ closed loop
    async def closed_cell(self, base, conc, n, wl):
        sem = asyncio.Semaphore(conc)

        async def gated():
            async with sem:
                return await self.job(base, wl)
        t0 = time.perf_counter()
        res = await asyncio.gather(*[gated() for _ in range(n)])
        wall = time.perf_counter() - t0
        ok = sum(r is not None and r["ttft"] is not None for r in res)
        return ok / wall if wall > 0 else 0.0

    # ------------------------------------------------------------ open loop
    async def open_cell(self, base, rate, wl, duration=None, arrivals=None):
        tasks, t_end, sent = [], time.time() + (duration or 1e12), 0
        while time.time() < t_end and (arrivals is None or sent < arrivals):
            tasks.append(asyncio.create_task(self.job(base, wl)))
            sent += 1
            await asyncio.sleep(random.expovariate(rate))   # Poisson arrivals
        await asyncio.gather(*tasks)


def past_deadline(a, label):
    if a.deadline_epoch and time.time() > a.deadline_epoch:
        print(f"[deadline] skipping {label}")
        return True
    return False


# ---------------------------------------------------------------- main
async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", default="auto", help="served model name; auto = first of /v1/models")
    ap.add_argument("--engine", required=True, help="label: vllm | trtllm | mock-a | <model key> ...")
    ap.add_argument("--mode", choices=["closed", "open", "both"], default="closed")
    ap.add_argument("--conc", nargs="+", type=int, default=[1, 4, 8])
    ap.add_argument("--rate", nargs="+", type=float, default=[1.0],
                    help="open mode: absolute arrival rates (req/s)")
    ap.add_argument("--rate-frac", nargs="+", type=float, default=[0.5, 1.0, 1.5, 2.0],
                    help="both mode: rates as multiples of the closed max-conc req/s")
    ap.add_argument("--per-cell", type=int, default=18,
                    help="closed mode: queries per (workload x concurrency) cell")
    ap.add_argument("--duration", type=float, default=45,
                    help="open mode: seconds of arrivals per (workload x rate) cell")
    ap.add_argument("--arrivals", type=int, default=None,
                    help="open mode: stop after this many arrivals instead of --duration")
    ap.add_argument("--max-tokens", type=int, default=120)
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--thinking", choices=["off", "on", "server"], default="off",
                    help="chat_template_kwargs.enable_thinking; server = send nothing")
    ap.add_argument("--ignore-eos", action="store_true",
                    help="generate exactly --max-tokens per request (vLLM/TRT-LLM extension)")
    ap.add_argument("--workloads", nargs="+", default=list(WORKLOADS),
                    choices=list(WORKLOADS))
    ap.add_argument("--no-calibrate", action="store_true")
    ap.add_argument("--warmup", type=int, default=2, help="unrecorded requests before the matrix")
    ap.add_argument("--deadline-epoch", type=float, default=0,
                    help="skip cells that would start after this unix time (Slurm safety)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None,
                    help="default: results/results_<engine>.csv (one file per "
                         "engine owner; report.py merges them)")
    args = ap.parse_args()
    if args.out is None:
        args.out = f"results/results_{args.engine}.csv"
    random.seed(args.seed)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    client = AsyncOpenAI(base_url=args.base_url, api_key="not-needed", timeout=900,
                         max_retries=0)
    if args.model == "auto":
        args.model = (await client.models.list()).data[0].id
    chat_kwargs = ({"enable_thinking": args.thinking == "on"}
                   if args.thinking != "server" else None)
    if not args.no_calibrate:
        calibrate(args.base_url, args.model, args.workloads, chat_kwargs)

    f, w = writer_for(args.out)
    b = Bench(args, client, w, f)
    run_id = uuid.uuid4().hex[:8]
    common = dict(run_id=run_id, engine=args.engine, model=args.model,
                  thinking=args.thinking, max_tokens=args.max_tokens)

    if args.warmup:
        print(f"[{args.engine}] warmup x{args.warmup}")
        null = open(os.devnull, "w", newline="")
        b_w = Bench(args, client, csv.DictWriter(null, fieldnames=FIELDS), null)
        await asyncio.gather(*[b_w.job(dict(common), args.workloads[0])
                               for _ in range(args.warmup)])

    total, capacity = 0, {}
    if args.mode in ("closed", "both"):
        for wl in args.workloads:
            for c in args.conc:
                if past_deadline(args, f"closed {wl} conc={c}"):
                    continue
                base = dict(common, mode="closed", workload=wl, target_conc=c,
                            arrival_rate="", rate_frac="")
                print(f"[{args.engine}] closed {wl} conc={c} n={args.per_cell}", flush=True)
                rps = await b.closed_cell(base, c, args.per_cell, wl)
                if c == max(args.conc):
                    capacity[wl] = rps
                print(f"    -> {rps:.3f} req/s", flush=True)
                total += args.per_cell
    if args.mode in ("open", "both"):
        for wl in args.workloads:
            if args.mode == "both":
                if wl not in capacity:
                    continue
                rates = [(round(fr * capacity[wl], 4), fr) for fr in args.rate_frac]
            else:
                rates = [(r, "") for r in args.rate]
            for r, fr in rates:
                if r <= 0 or past_deadline(args, f"open {wl} rate={r}"):
                    continue
                base = dict(common, mode="open", workload=wl, target_conc="",
                            arrival_rate=r, rate_frac=fr)
                span = f"{args.arrivals} arrivals" if args.arrivals else f"{args.duration}s"
                print(f"[{args.engine}] open {wl} rate={r}/s ({fr or '-'}x) for {span}", flush=True)
                await b.open_cell(base, r, wl, None if args.arrivals else args.duration,
                                  args.arrivals)
                total += args.arrivals or 0
    f.close()
    print(f"run {run_id} complete, ~{total or 'rate-driven'} queries -> {args.out}")

if __name__ == "__main__":
    asyncio.run(main())
