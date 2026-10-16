"""The tool loop: streaming chat completions with MCP tools until the model gives an answer.

    rec = await run_with_tools(client, model, messages, extra_body, toolbox,
                               max_tokens=cap, temperature=0.0, seed=0)

Each round streams one chat completion with the toolbox's `tools`. If the model asks for tools,
the calls run through MCP (the calls of one round run concurrently), the assistant turn (with
its reasoning, for interleaved thinking) and the tool results are appended, and the next round
starts. The round without tool calls is the answer. Timing covers the whole loop, so time in
tools counts toward latency:
  ttft_s  first streamed token of any kind (reasoning, content or tool call) in round 1
  ttfa_s  first content token of the final round (the answer the student reads)
  total_s request start to the last token of the final round
`max_tokens` is the completion budget for the whole loop: each round gets what is left.
The thinking budget also spans the whole loop: later rounds receive what remains,
and thinking is disabled once that budget is spent.
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any

TOOL_MARKUP = ("<tool_call>", "<function=")


def _delta_reasoning(d: Any) -> str | None:
    """Same lookup as loadgen.py: vLLM streams thinking as `reasoning` or `reasoning_content`."""
    extra = getattr(d, "model_extra", None) or {}
    return (getattr(d, "reasoning_content", None) or getattr(d, "reasoning", None)
            or extra.get("reasoning_content") or extra.get("reasoning"))


def _get(obj: Any, name: str) -> Any:
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


async def _stream_round(client, model, messages, tools, tool_choice, max_tokens, temperature,
                        seed, extra_body, t0: float, state: dict) -> dict:
    kw: dict[str, Any] = dict(model=model, messages=messages, stream=True,
                              max_tokens=max_tokens, temperature=temperature,
                              stream_options={"include_usage": True})
    if tools:
        kw["tools"] = tools
        kw["tool_choice"] = tool_choice
    if seed is not None:
        kw["seed"] = seed
    if extra_body:
        kw["extra_body"] = extra_body
    content: list[str] = []
    reasoning: list[str] = []
    calls: dict[int, dict] = {}
    first_content = None
    finish, usage = "", None
    n_reason_chunks = n_chunks = 0
    stream = await client.chat.completions.create(**kw)
    async for ch in stream:
        if _get(ch, "usage"):
            usage = _get(ch, "usage")
        choices = _get(ch, "choices")
        if not choices:
            continue
        c0 = choices[0]
        d = _get(c0, "delta")
        r = _delta_reasoning(d) if d is not None else None
        c = _get(d, "content") if d is not None else None
        tcs = _get(d, "tool_calls") if d is not None else None
        if r or c or tcs:
            now = time.perf_counter() - t0
            if state["ttft"] is None:
                state["ttft"] = now
            if c and first_content is None:
                first_content = now
            n_chunks += 1
            n_reason_chunks += bool(r)
        if r:
            reasoning.append(r)
        if c:
            content.append(c)
        for tc in tcs or []:
            idx = _get(tc, "index")
            idx = len(calls) if idx is None else idx
            slot = calls.setdefault(idx, {"id": None, "name": "", "arguments": ""})
            if _get(tc, "id"):
                slot["id"] = _get(tc, "id")
            fn = _get(tc, "function")
            if fn is not None:
                if _get(fn, "name"):
                    slot["name"] += _get(fn, "name")
                if _get(fn, "arguments"):
                    slot["arguments"] += _get(fn, "arguments")
        if _get(c0, "finish_reason"):
            finish = _get(c0, "finish_reason")
    end = time.perf_counter() - t0
    if not finish:
        raise RuntimeError("incomplete_stream")
    completion = _get(usage, "completion_tokens") if usage is not None else None
    details = _get(usage, "completion_tokens_details") if usage is not None else None
    r_tok = _get(details, "reasoning_tokens") if details is not None else None
    if r_tok is None:
        r_tok = n_reason_chunks
    if completion is None:  # no usage chunk: fall back to chunk counts like loadgen
        completion, r_tok = n_chunks, n_reason_chunks
    r_tok = r_tok or 0
    return {
        "content": "".join(content), "reasoning": "".join(reasoning),
        "calls": [calls[i] for i in sorted(calls)], "finish": finish,
        "first_content": first_content, "end": end,
        "completion_tokens": int(completion), "reasoning_tokens": int(r_tok),
        "prompt_tokens": int(_get(usage, "prompt_tokens") or 0) if usage is not None else 0,
    }


async def run_with_tools(client, model: str, messages: list[dict], extra_body: dict | None,
                         session, max_rounds: int = 6, *, max_tokens: int = 4096,
                         temperature: float = 0.0, seed: int | None = None,
                         tool_choice: str = "auto") -> dict:
    """Run the tool loop for one question. Returns the record fields of CONTRACTS.md:
    answer_text, reasoning_text, tool_calls [{tool, args, rtt_s, ok, result}], tool_time_s,
    ttft_s, ttfa_s, total_s, reasoning_tokens, answer_tokens, finish_reason, hit_cap, error;
    plus n_rounds, prompt_tokens (summed prefill), rounds (per-round summary) and
    unparsed_tool_markup (tool-call text that the server's parser left in the answer)."""
    msgs = [dict(m) for m in messages]
    tools = session.openai_tools() if session is not None else []
    t0 = time.perf_counter()
    state = {"ttft": None}
    log: list[dict] = []
    rounds: list[dict] = []
    reasoning_parts: list[str] = []
    tool_time = 0.0
    used = r_sum = p_sum = 0
    answer, finish, error, ttfa = "", "", None, None
    try:
        for rnd in range(max_rounds):
            budget = max_tokens - used
            if budget <= 0:
                finish = "length"
                break
            body = dict(extra_body) if extra_body else None
            if body is not None and body.get("thinking_token_budget") is not None:
                remaining_thinking = max(0, int(body["thinking_token_budget"]) - r_sum)
                if remaining_thinking:
                    body["thinking_token_budget"] = remaining_thinking
                else:
                    body.pop("thinking_token_budget")
                    body["chat_template_kwargs"] = {**body.get("chat_template_kwargs", {}),
                                                      "enable_thinking": False}
            res = await _stream_round(client, model, msgs, tools, tool_choice, budget,
                                      temperature, seed, body, t0, state)
            used += res["completion_tokens"]
            r_sum += res["reasoning_tokens"]
            p_sum += res["prompt_tokens"]
            thinking_limit = (extra_body or {}).get("thinking_token_budget")
            if thinking_limit is not None and r_sum > thinking_limit:
                raise RuntimeError(f"thinking_budget_exceeded ({r_sum} > {thinking_limit})")
            if res["reasoning"]:
                reasoning_parts.append(res["reasoning"])
            summary = {"round": rnd, "finish_reason": res["finish"],
                       "reasoning_tokens": res["reasoning_tokens"],
                       "answer_tokens": res["completion_tokens"] - res["reasoning_tokens"],
                       "n_tool_calls": len(res["calls"])}
            rounds.append(summary)
            if not res["calls"]:
                answer, finish, ttfa = res["content"], res["finish"], res["first_content"]
                break
            # Tool round: keep the model's own turn (reasoning included) and run its calls.
            if res["content"].strip():
                summary["content"] = res["content"]
            calls = []
            for i, c in enumerate(res["calls"]):
                cid = c["id"] or f"call_{rnd}_{i}"
                calls.append({"id": cid, "type": "function",
                              "function": {"name": c["name"], "arguments": c["arguments"] or "{}"}})
            turn: dict[str, Any] = {"role": "assistant", "content": res["content"],
                                    "tool_calls": calls}
            if res["reasoning"]:
                turn["reasoning"] = res["reasoning"]
            msgs.append(turn)
            t_tools = time.perf_counter()
            results = await asyncio.gather(*(session.call(c["function"]["name"],
                                                          c["function"]["arguments"])
                                             for c in calls))
            tool_time += time.perf_counter() - t_tools
            for c, (text, entry) in zip(calls, results):
                log.append(entry)
                msgs.append({"role": "tool", "tool_call_id": c["id"], "content": text})
            if res["finish"] == "length":  # cut off mid tool call: no budget left anyway
                finish = "length"
                break
        else:
            finish = "max_rounds"
    except Exception as e:  # noqa: BLE001 - every failure is a data point, like loadgen
        error = f"{type(e).__name__}: {str(e)[:300]}"
    total = time.perf_counter() - t0
    if not error and not answer.strip():
        error = "no_answer"
    return {
        "answer_text": answer,
        "reasoning_text": "\n\n".join(reasoning_parts),
        "tool_calls": log,
        "tool_time_s": round(tool_time, 6),
        "ttft_s": None if state["ttft"] is None else round(state["ttft"], 4),
        "ttfa_s": None if ttfa is None else round(ttfa, 4),
        "total_s": round(total, 4),
        "reasoning_tokens": r_sum,
        "answer_tokens": used - r_sum,
        "finish_reason": finish or ("error" if error else ""),
        "hit_cap": finish == "length",
        "error": error,
        "n_rounds": len(rounds),
        "prompt_tokens": p_sum,
        "rounds": rounds,
        "unparsed_tool_markup": any(m in answer for m in TOOL_MARKUP),
    }
