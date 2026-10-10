"""CPU-only sanity check (runs on the login node): build the model on the meta device, list which
Linear layers the LoRA regex hits, count LoRA params, and show the exact chat-format token layout.

    HF_HUB_OFFLINE=1 ./ctr python quant_qlora/qlora/inspect_model.py --model google/gemma-4-E2B-it
"""

import argparse
import collections
import re

import torch
from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer

from common import SYSTEM_PROMPT, TARGET_MODULES_REGEX, end_of_turn_id, prompt_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-4-E2B-it")
    ap.add_argument("--r", type=int, default=16)
    args = ap.parse_args()

    cfg = AutoConfig.from_pretrained(args.model)
    with torch.device("meta"):
        model = AutoModelForImageTextToText.from_config(cfg, dtype=torch.bfloat16)

    pat = re.compile(TARGET_MODULES_REGEX)
    groups = collections.Counter()
    hit = collections.Counter()
    lora_params = 0
    examples = []
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            top = ".".join(name.split(".")[:2])
            groups[top] += 1
            if pat.fullmatch(name):
                hit[name.split(".")[-1]] += 1
                lora_params += args.r * (mod.in_features + mod.out_features)
                if len(examples) < 3:
                    examples.append(name)
        elif pat.fullmatch(name):
            raise SystemExit(f"regex matched a non-Linear module: {name} ({type(mod).__name__})")
    total = sum(p.numel() for p in model.parameters())
    print(f"model class: {type(model).__name__}, total params: {total/1e9:.2f} B")
    print("nn.Linear count by top-level prefix:", dict(groups))
    print("LoRA-targeted Linear count by suffix:", dict(hit), "total", sum(hit.values()))
    print("example targets:", examples)
    print(f"LoRA params at r={args.r}: {lora_params/1e6:.2f} M")
    vt = [n for n, _ in model.named_modules() if "vision_tower" in n and pat.fullmatch(n)]
    print("vision tower modules matched (must be 0):", len(vt))

    tok = AutoTokenizer.from_pretrained(args.model)
    ids = prompt_ids(tok, "What is the cutoff frequency?")
    print("prompt render:", repr(tok.decode(ids)))
    eot = end_of_turn_id(tok)
    print("<turn|> id:", eot, "eos:", tok.eos_token, tok.eos_token_id, "pad:", tok.pad_token, tok.pad_token_id)
    print("bos:", tok.bos_token, tok.bos_token_id, "padding_side:", tok.padding_side)
    full = tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "Q?"},
         {"role": "assistant", "content": "Hint: x"}], tokenize=False)
    print("full conversation render:", repr(full))


if __name__ == "__main__":
    main()
