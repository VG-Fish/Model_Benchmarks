"""Quick functional probe of a Nemotron-3.5-Bolt server before measuring (run inside ./ctr).

Checks, one request each at temperature 0:
  levels    off / medium_effort / full thinking, streaming: does the answer land in `content` and the
            thinking in `reasoning` (ultra_v3 only overrides the non-streaming parser)?
  nonstream thinking off and on without streaming, for comparison
  budget    thinking_token_budget 64 / 256 with full thinking and with medium_effort: is thinking cut
            at the budget, and does an answer follow?
  python -m phase0.nemotron.probe --base-url URL --out DIR/probe.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time

from sweep.client import make_client, stream_chat

MODEL = "nemo74b-iq2-base"
SYS = ("You are a teaching assistant for an introductory electrical and computer engineering lab course. "
       "Answer concisely.")
Q = "An RC low-pass filter uses R = 10 kΩ and C = 4.7 µF. What is its time constant and its -3 dB cutoff frequency?"
MSGS = [{"role": "system", "content": SYS}, {"role": "user", "content": Q}]
OFF = {"enable_thinking": False}
MED = {"enable_thinking": True, "medium_effort": True}
FULL = {"enable_thinking": True}


def brief(res: dict) -> dict:
    keep = ("ttft_s", "ttfa_s", "total_s", "prompt_tokens", "completion_tokens", "reasoning_tokens",
            "answer_tokens", "finish_reason", "error")
    out = {k: res.get(k) for k in keep}
    out["answer_head"] = (res.get("answer_text") or "")[:300]
    out["answer_tail"] = (res.get("answer_text") or "")[-150:]
    out["reasoning_head"] = (res.get("reasoning_text") or "")[:200]
    out["reasoning_tail"] = (res.get("reasoning_text") or "")[-200:]
    out["answer_chars"] = len(res.get("answer_text") or "")
    out["reasoning_chars"] = len(res.get("reasoning_text") or "")
    tt = (res.get("total_s") or 0) - (res.get("ttft_s") or 0)
    out["decode_tok_s"] = round((res.get("completion_tokens") or 0) / tt, 2) if tt > 0 else None
    return out


async def nonstream(client, ctk: dict) -> dict:
    t = time.perf_counter()
    try:
        r = await client.chat.completions.create(model=MODEL, messages=MSGS, max_tokens=3000, temperature=0.0,
                                                 extra_body={"chat_template_kwargs": ctk})
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"[:500]}
    m = r.choices[0].message
    extra = getattr(m, "model_extra", None) or {}
    reasoning = getattr(m, "reasoning_content", None) or getattr(m, "reasoning", None) or extra.get("reasoning") \
        or extra.get("reasoning_content") or ""
    det = getattr(r.usage, "completion_tokens_details", None)
    return {"total_s": round(time.perf_counter() - t, 3), "finish_reason": r.choices[0].finish_reason,
            "completion_tokens": r.usage.completion_tokens,
            "reasoning_tokens": getattr(det, "reasoning_tokens", None),
            "content_head": (m.content or "")[:300], "content_chars": len(m.content or ""),
            "reasoning_chars": len(reasoning), "reasoning_head": reasoning[:200]}


async def main_async(a) -> dict:
    client = make_client(a.base_url, timeout_s=900)
    out: dict = {"base_url": a.base_url}
    # warm-up (CUDA graphs / JIT on first use)
    await stream_chat(client, MODEL, MSGS, max_tokens=64, extra_body={"chat_template_kwargs": OFF})
    for name, ctk in (("off", OFF), ("medium", MED), ("high", FULL)):
        res = await stream_chat(client, MODEL, MSGS, max_tokens=4000, extra_body={"chat_template_kwargs": ctk})
        out[f"stream_{name}"] = brief(res)
        print(name, json.dumps(out[f"stream_{name}"])[:900], flush=True)
    for name, ctk in (("off", OFF), ("high", FULL)):
        out[f"nonstream_{name}"] = await nonstream(client, ctk)
        print("nonstream", name, json.dumps(out[f"nonstream_{name}"])[:600], flush=True)
    for name, ctk in (("high", FULL), ("medium", MED)):
        for b in (64, 256):
            res = await stream_chat(client, MODEL, MSGS, max_tokens=b + 1500,
                                    extra_body={"chat_template_kwargs": ctk, "thinking_token_budget": b})
            out[f"budget_{name}_{b}"] = brief(res)
            print("budget", name, b, json.dumps(out[f"budget_{name}_{b}"])[:900], flush=True)
    # 8 concurrent thinking-off requests: aggregate decode rate
    t = time.perf_counter()
    rs = await asyncio.gather(*(stream_chat(client, MODEL, MSGS, max_tokens=400, extra_body={"chat_template_kwargs": OFF})
                                for _ in range(8)))
    wall = time.perf_counter() - t
    toks = sum(r.get("completion_tokens") or 0 for r in rs)
    out["conc8_off"] = {"wall_s": round(wall, 2), "completion_tokens": toks, "agg_tok_s": round(toks / wall, 1),
                        "per_req_decode_tok_s": [brief(r)["decode_tok_s"] for r in rs],
                        "errors": [r["error"] for r in rs if r["error"]]}
    print("conc8_off", json.dumps(out["conc8_off"]), flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = asyncio.run(main_async(a))
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
