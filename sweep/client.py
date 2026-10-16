"""One streaming chat request -> one record (sweep/CONTRACTS.md "Records").

Timing follows loadgen/loadgen.py `one()`: client-side perf_counter from the send,
  ttft_s   first streamed token of any kind (reasoning or answer)
  ttfa_s   first answer token (what a student waits for when thinking is hidden)
  total_s  stream closed: the full answer
Token counts are the server's (stream_options.include_usage): reasoning_tokens from
usage.completion_tokens_details (vLLM fills it when --reasoning-parser is set), answer_tokens =
completion - reasoning. Chunk counts are only a fallback: with MTP one chunk can carry several
tokens, so they undercount.

hit_cap: thinking reached the cap (cap_tokens, 4,096 by default); hit_budget: thinking reached
the limit actually sent (the budget at low/medium). With n > 1 (best-of-3) usage is summed over
samples, so the per-sample mean is compared.
"""
from __future__ import annotations

import time

from sweep.voting import select_answer

CAP_TOL = 2          # thinking within this many tokens of the limit counts as stopped by it
OPENAI_SAMPLING = ("temperature", "top_p", "presence_penalty", "frequency_penalty")

RECORD_FIELDS = (
    "config_id", "question_id", "kind", "level", "mechanism", "budget_tokens", "cap_tokens",
    "temperature", "seed", "concurrency", "ttft_s", "ttfa_s", "total_s", "reasoning_tokens",
    "answer_tokens", "finish_reason", "hit_cap", "answer_text", "reasoning_text", "tool_calls",
    "tool_time_s", "n_samples", "error",
    # extras beyond the contract
    "prompt_tokens", "max_tokens", "hit_budget", "t_start_epoch",
)


def make_client(base_url: str, timeout_s: float = 1800.0):
    from openai import AsyncOpenAI  # lazy: unit tests import this module without openai
    return AsyncOpenAI(base_url=base_url, api_key="EMPTY", timeout=timeout_s, max_retries=0)


def _delta_reasoning(d):
    extra = getattr(d, "model_extra", None) or {}
    return (getattr(d, "reasoning_content", None) or getattr(d, "reasoning", None)
            or extra.get("reasoning_content") or extra.get("reasoning"))


def split_sampling(sampling: dict | None) -> tuple[dict, dict]:
    """(kwargs the OpenAI client takes natively, the rest for extra_body: top_k, min_p, ...)."""
    native, extra = {}, {}
    for k, v in (sampling or {}).items():
        (native if k in OPENAI_SAMPLING else extra)[k] = v
    return native, extra


async def stream_chat(client, model: str, messages: list[dict], *, max_tokens: int,
                      extra_body: dict | None = None, sampling: dict | None = None,
                      seed: int | None = None, n: int = 1) -> dict:
    """Send one streaming request; return timings, token counts and texts (no exception escapes)."""
    native, extra = split_sampling(sampling or {"temperature": 0.0})
    body = {**(extra_body or {}), **extra}
    t0 = time.perf_counter()
    ttft = ttfa = None
    sample_ttfa = [None] * n
    answer = [[] for _ in range(n)]
    reason = [[] for _ in range(n)]
    finish = [""] * n
    n_ans_chunks = n_reason_chunks = 0
    usage, err = None, ""
    try:
        stream = await client.chat.completions.create(
            model=model, messages=messages, stream=True, max_tokens=max_tokens, n=n, seed=seed,
            stream_options={"include_usage": True}, extra_body=body or None, **native)
        async for ch in stream:
            if getattr(ch, "usage", None):
                usage = ch.usage
            for c in ch.choices or []:
                i = c.index if c.index is not None and c.index < n else 0
                r, a = _delta_reasoning(c.delta), c.delta.content
                if r or a:
                    now = time.perf_counter() - t0
                    if ttft is None:
                        ttft = now
                    if a and ttfa is None:
                        ttfa = now
                    if a and sample_ttfa[i] is None:
                        sample_ttfa[i] = now
                if r:
                    reason[i].append(r)
                    n_reason_chunks += 1
                if a:
                    answer[i].append(a)
                    n_ans_chunks += 1
                if c.finish_reason:
                    finish[i] = c.finish_reason
    except Exception as e:  # noqa: BLE001 - every failure becomes a recorded error
        err = f"{type(e).__name__}: {e}"[:1000]
    total = time.perf_counter() - t0
    completion = getattr(usage, "completion_tokens", None)
    details = getattr(usage, "completion_tokens_details", None)
    reasoning = getattr(details, "reasoning_tokens", None)
    if reasoning is None:
        reasoning = n_reason_chunks
    if completion is None:
        completion = n_reason_chunks + n_ans_chunks
    if not err and ttft is None:
        err = "no_tokens"
    if not err and any(not f for f in finish):
        err = "incomplete_stream"
    texts = ["".join(x) for x in answer]
    samples = [{"answer_text": t, "reasoning_text": "".join(r), "finish_reason": f}
               for t, r, f in zip(texts, reason, finish)]
    vote = select_answer(samples) if n > 1 else None
    selected = vote["selected_index"] if vote else 0
    total = time.perf_counter() - t0
    return {
        "ttft_s": ttft, "ttfa_s": sample_ttfa[selected], "total_s": total,
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": completion, "reasoning_tokens": reasoning,
        "answer_tokens": max(0, completion - reasoning),
        "finish_reason": finish[selected],
        "answer_text": texts[selected], "reasoning_text": "".join(reason[selected]),
        "samples": samples if n > 1 else None, "vote": vote,
        "error": err,
    }


def _r(x, nd=4):
    return None if x is None else round(x, nd)


def to_record(base: dict, res: dict, *, max_tokens: int, n_samples: int = 1,
              t_start_epoch: float | None = None) -> dict:
    """Merge the per-request context (`base`) with a result dict into one contract record.
    `res` may come from stream_chat or from sweep.tools.run_with_tools."""
    cap, limit = base.get("cap_tokens"), base.get("_limit_tokens")
    think = res.get("reasoning_tokens") or 0
    per_sample = think / max(1, n_samples)
    rec = {k: base.get(k) for k in RECORD_FIELDS}
    rec.update(
        ttft_s=_r(res.get("ttft_s")), ttfa_s=_r(res.get("ttfa_s")), total_s=_r(res.get("total_s")),
        reasoning_tokens=res.get("reasoning_tokens"), answer_tokens=res.get("answer_tokens"),
        finish_reason=res.get("finish_reason"),
        hit_cap=bool(cap) and per_sample >= cap - CAP_TOL,
        hit_budget=bool(limit) and per_sample >= limit - CAP_TOL,
        answer_text=res.get("answer_text", ""), reasoning_text=res.get("reasoning_text", ""),
        tool_calls=res.get("tool_calls") or [], tool_time_s=_r(res.get("tool_time_s") or 0.0),
        n_samples=n_samples, error=res.get("error") or "",
        prompt_tokens=res.get("prompt_tokens"), max_tokens=max_tokens,
        t_start_epoch=_r(t_start_epoch, 3),
    )
    if res.get("samples"):
        rec["samples"] = res["samples"]
    if res.get("vote"):
        rec["vote"] = res["vote"]
    return rec


async def run_request(client, model: str, messages: list[dict], base: dict, *, max_tokens: int,
                      extra_body: dict | None, sampling: dict | None, seed: int | None,
                      n: int = 1) -> dict:
    """stream_chat + to_record: the record for one measured question."""
    t_epoch = time.time()
    res = await stream_chat(client, model, messages, max_tokens=max_tokens, extra_body=extra_body,
                            sampling=sampling, seed=seed, n=n)
    return to_record(base, res, max_tokens=max_tokens, n_samples=n, t_start_epoch=t_epoch)
