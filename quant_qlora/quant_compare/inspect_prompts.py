#!/usr/bin/env python3
"""Render the chat template exactly as the server will (enable_thinking=False) and count prompt
tokens per eval item for both 31B checkpoints. Writes results/prompt_render.json.
Run on the login node: HF_HUB_OFFLINE=1 ./ctr python quant_qlora/quant_compare/inspect_prompts.py"""
from __future__ import annotations

import json
from pathlib import Path

from transformers import AutoTokenizer

HERE = Path(__file__).parent
items = [json.loads(l) for l in (HERE / "eval_set.jsonl").read_text().splitlines() if l.strip()]
out: dict = {"models": {}}
for model in ("google/gemma-4-31B-it", "google/gemma-4-31B-it-qat-w4a16-ct"):
    tok = AutoTokenizer.from_pretrained(model)
    counts = {}
    for it in items:
        ids = tok.apply_chat_template(it["messages"], add_generation_prompt=True, enable_thinking=False,
                                      tokenize=True)
        if hasattr(ids, "keys"):  # transformers 5 returns a BatchEncoding
            ids = ids["input_ids"]
        counts[it["id"]] = len(ids)
    rendered = tok.apply_chat_template(items[0]["messages"], add_generation_prompt=True,
                                       enable_thinking=False, tokenize=False)
    rendered_think = tok.apply_chat_template(items[0]["messages"], add_generation_prompt=True,
                                             enable_thinking=True, tokenize=False)
    out["models"][model] = {"prompt_tokens": counts, "rendered_first_item_thinking_off": rendered,
                            "rendered_first_item_thinking_on": rendered_think}
    print(model, {k: v for k, v in counts.items() if k.startswith("long")}, "min", min(counts.values()),
          "max", max(counts.values()))
a, b = out["models"].values()
out["identical_prompts"] = a["prompt_tokens"] == b["prompt_tokens"] and \
    a["rendered_first_item_thinking_off"] == b["rendered_first_item_thinking_off"]
print("identical prompts across checkpoints:", out["identical_prompts"])
print("--- rendered (thinking off) ---\n" + a["rendered_first_item_thinking_off"])
print("--- tail with thinking on ---\n" + a["rendered_first_item_thinking_on"][-80:])
(HERE / "results").mkdir(exist_ok=True)
(HERE / "results" / "prompt_render.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
