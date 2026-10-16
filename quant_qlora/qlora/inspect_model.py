"""CPU-only sanity check (runs on the login node): build the model on the meta device, list every
nn.Linear in the language model by (layer kind, name), mark which the LoRA regex hits, count LoRA
params, and show the chat-template rendering + loss mask of a sample record.

    HF_HUB_OFFLINE=1 ./ctr python quant_qlora/qlora/inspect_model.py --model ukisai/Swift-1.5-Ornith-9B
"""

import argparse
import collections
import re

import torch
from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer

from chat_data import build_example
from common import SYSTEM_PROMPT, TARGET_MODULES_REGEX


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ukisai/Swift-1.5-Ornith-9B")
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--target-modules", default=TARGET_MODULES_REGEX)
    args = ap.parse_args()

    cfg = AutoConfig.from_pretrained(args.model)
    with torch.device("meta"):
        model = AutoModelForImageTextToText.from_config(cfg, dtype=torch.bfloat16)

    pat = re.compile(args.target_modules)
    groups = collections.Counter()
    linears = collections.OrderedDict()  # "kind.name" -> [count, in, out, targeted]
    lora_params = 0
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            top = ".".join(name.split(".")[:2])
            groups[top] += 1
            m = re.match(r"^model\.language_model\.layers\.\d+\.(.*)$", name)
            if m:
                key = m.group(1)
                hit = bool(pat.fullmatch(name))
                row = linears.setdefault(key, [0, mod.in_features, mod.out_features, hit])
                row[0] += 1
            if pat.fullmatch(name):
                lora_params += args.r * (mod.in_features + mod.out_features)
        elif pat.fullmatch(name):
            raise SystemExit(f"regex matched a non-Linear module: {name} ({type(mod).__name__})")
    total = sum(p.numel() for p in model.parameters())
    print(f"model class: {type(model).__name__}, total params: {total/1e9:.2f} B")
    print("nn.Linear count by top-level prefix:", dict(groups))
    print(f"{'language-model Linear':40s} {'count':>5s} {'in':>6s} {'out':>6s}  LoRA")
    for k, (n, i, o, hit) in linears.items():
        print(f"{k:40s} {n:5d} {i:6d} {o:6d}  {'yes' if hit else '-'}")
    print(f"LoRA params at r={args.r}: {lora_params/1e6:.2f} M")
    other = [n for n, _ in model.named_modules() if pat.fullmatch(n) and not n.startswith("model.language_model.")]
    print("modules matched outside the language model (must be 0):", len(other))

    tok = AutoTokenizer.from_pretrained(args.model)
    print("eos:", tok.eos_token, tok.eos_token_id, "pad:", tok.pad_token, tok.pad_token_id)
    for think in ("", "The cutoff is where X_C = R."):
        rec = {"id": f"demo-think={bool(think)}", "messages": [
            {"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "What is the cutoff frequency?"},
            {"role": "assistant", "content": "Hint: x", "reasoning_content": think}]}
        e = build_example(tok, rec, 4096)
        ids, lab = e["input_ids"], e["labels"]
        print(f"--- {rec['id']}: full render: {tok.decode(ids)!r}")
        print("    supervised:", repr(tok.decode([t for t in lab if t != -100])))


if __name__ == "__main__":
    main()
