"""Make a vLLM-ready copy of a Gemma 4 PEFT LoRA adapter (needed for gemma-4-31B; a no-op for E2B).

Why: Gemma 4 31B's 10 full-attention layers use `attention_k_eq_v`: there is no v_proj, and HF
transformers computes V from the *same* k_proj output as K (`value_states = key_states`, then
k_norm/RoPE on K and v_norm on V). So in HF + PEFT the k_proj LoRA delta reaches both K and V.

vLLM 0.30 instead fuses q/k/v into one `qkv_proj`, fills the V slot with a copy of the base k_proj
weight (gemma4.py `_weight_iterator`), and packs LoRA per slice (lora/model_manager.py
`_create_merged_loras_inplace`): the adapter has no v_proj tensors for those layers, so the V slot
gets *no* LoRA delta and serving silently diverges from training. Duplicating each such layer's
k_proj lora_A/lora_B under the v_proj name restores the HF math exactly (V = v_norm(x(W_k + BA)^T)).

    ./ctr python quant_qlora/serving/make_vllm_adapter.py \
        --adapter quant_qlora/qlora/outputs/31b/adapter --base google/gemma-4-31B-it \
        --out ~/.cache/task4_adapters/31b_vllm

The output only serves vLLM (PEFT would warn about v_proj keys with no module). adapter_config.json
is copied unchanged (its regex already matches v_proj; vLLM checks tensor names, not the regex).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import time
from pathlib import Path


def k_eq_v_layers(base: str) -> list[int]:
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(base)
    t = getattr(cfg, "text_config", cfg)
    if not getattr(t, "attention_k_eq_v", False):
        return []
    return [i for i, lt in enumerate(t.layer_types) if lt == "full_attention"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--base", required=True, help="HF id or local dir of the base the adapter targets")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from safetensors.torch import load_file, save_file

    src, out = Path(args.adapter), Path(args.out).expanduser()
    t0 = time.perf_counter()
    layers = k_eq_v_layers(args.base)
    # read fully into RAM (no mmap-backed tensors reach save_file / any GPU copy)
    tensors = {k: v.clone() for k, v in load_file(str(src / "adapter_model.safetensors")).items()}
    n_in = len(tensors)
    added = []
    for key in sorted(tensors):
        m = re.search(r"\.layers\.(\d+)\.self_attn\.k_proj\.(lora_[AB])\.weight$", key)
        if not m or int(m.group(1)) not in layers:
            continue
        vkey = key.replace(".self_attn.k_proj.", ".self_attn.v_proj.")
        if vkey in tensors:
            raise SystemExit(f"{vkey} already exists; is this layer really k_eq_v?")
        tensors[vkey] = tensors[key].clone()
        added.append(vkey)
    out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out / "adapter_model.safetensors"), metadata={"format": "pt"})
    shutil.copy2(src / "adapter_config.json", out / "adapter_config.json")
    info = {
        "source_adapter": str(src.resolve()),
        "base": args.base,
        "k_eq_v_layers": layers,
        "tensors_in": n_in,
        "tensors_out": len(tensors),
        "added_v_proj_tensors": added,
        "seconds": round(time.perf_counter() - t0, 1),
        "note": "v_proj LoRA = copy of k_proj LoRA in attention_k_eq_v layers, for vLLM's fused qkv_proj",
    }
    (out / "vllm_patch.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps({k: v for k, v in info.items() if k != "added_v_proj_tensors"}, indent=1))
    print(f"added {len(added)} tensors, e.g. {added[:2]}")


if __name__ == "__main__":
    main()
