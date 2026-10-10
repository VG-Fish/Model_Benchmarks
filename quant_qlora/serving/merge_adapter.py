"""Fallback deployment path: merge a PEFT LoRA adapter into the bf16 base with merge_and_unload() and
save a plain HF checkpoint that vLLM serves without --enable-lora (no LoRA kernels at all).

    ./ctr python quant_qlora/serving/merge_adapter.py --base google/gemma-4-E2B-it \
        --adapter quant_qlora/qlora/outputs/e2b/adapter --out ~/.cache/task4_merged/e2b

Loads on the CPU by default (this sidesteps GB10 bug 1, the NFS-mmap -> GPU copy hang, entirely;
--device cuda uses qlora/common.py's patch_transformers_loading workaround instead). Needs about
2x the bf16 size in RAM transiently (E2B ~10 GB; 31B ~62 GB on disk, ~120 GB peak, so do it on a GB10
node with nothing else running). Use the ORIGINAL bf16 base (or the 15-shard reshard), never the
NF4 or W4A16 one: merging into quantized weights would round the delta away.
attention_k_eq_v layers need no special care here: the k_proj delta is merged into k_proj and vLLM
copies the merged k_proj into the V slot, which equals HF's V = k_proj(x).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "qlora"))
from common import current_rss_gb, patch_transformers_loading, prefetch, rss_gb  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="bf16 base: HF id or local dir")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--max-shard-size", default="4GB")
    args = ap.parse_args()

    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    out = Path(args.out).expanduser()
    stats: dict = {"base": args.base, "adapter": str(Path(args.adapter).resolve()), "device": args.device}
    t0 = time.perf_counter()
    if args.device == "cuda":
        patch_transformers_loading()
    model = AutoModelForImageTextToText.from_pretrained(
        args.base, dtype=torch.bfloat16, device_map={"": 0 if args.device == "cuda" else "cpu"})
    stats["load_base_s"] = round(time.perf_counter() - t0, 1)

    t1 = time.perf_counter()
    for f in Path(args.adapter).iterdir():
        prefetch(f)
    model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
    # Sample a few LoRA'd modules (first q_proj, a middle down_proj, last o_proj) to check the merge.
    # The fp32 LoRA delta is tiny next to the weights (|dW| ~1e-3), close to bf16's resolution, so
    # the merged bf16 weight keeps only part of it: report how much (cosine / norm ratio of the
    # realized W1 - W0 vs. the exact delta) instead of expecting W1 == W0 + dW.
    lora_mods = [(n, m) for n, m in model.named_modules() if hasattr(m, "lora_A") and hasattr(m, "base_layer")]
    downs = [x for x in lora_mods if x[0].endswith("mlp.down_proj")]
    picks = [lora_mods[0], downs[len(downs) // 2], [x for x in lora_mods if x[0].endswith("o_proj")][-1]]
    saved = {n: (m.base_layer.weight.detach().float().clone(), m.get_delta_weight("default").detach().float())
             for n, m in picks}
    merged = model.merge_and_unload()
    live = dict(merged.named_modules())
    checks = {}
    for n, (w0, delta) in saved.items():
        eff = live[n.replace("base_model.model.", "", 1)].weight.detach().float() - w0
        cos = torch.nn.functional.cosine_similarity(eff.flatten(), delta.flatten(), dim=0).item()
        checks[n.split("layers.", 1)[1]] = {
            "delta_absmax": round(delta.abs().max().item(), 6),
            "cos_realized_vs_exact_delta": round(cos, 4),
            "norm_ratio_realized_over_exact": round((eff.norm() / delta.norm()).item(), 4)}
    stats.update(attach_merge_s=round(time.perf_counter() - t1, 1), merged_lora_modules=len(lora_mods),
                 merge_checks=checks, lora_left=sum(1 for n, _ in merged.named_modules() if "lora_" in n))
    print(json.dumps(stats, indent=1), flush=True)
    assert stats["lora_left"] == 0 and all(c["cos_realized_vs_exact_delta"] > 0.5 for c in checks.values()), stats

    t2 = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out, max_shard_size=args.max_shard_size)
    AutoProcessor.from_pretrained(args.base).save_pretrained(out)  # tokenizer + chat_template.jinja
    src = Path(args.base) if Path(args.base).is_dir() else Path(snapshot_download(args.base, local_files_only=True))
    for f in ("chat_template.jinja", "generation_config.json"):  # keep the originals byte-identical
        if (src / f).exists():
            shutil.copy2(src / f, out / f)
    stats["save_s"] = round(time.perf_counter() - t2, 1)
    stats["out"] = str(out)
    stats["out_bytes"] = sum(p.stat().st_size for p in out.iterdir())
    stats["peak_rss_gb"] = round(rss_gb(), 1)
    stats["rss_end_gb"] = round(current_rss_gb(), 1)
    (out / "merge_info.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=1), flush=True)


if __name__ == "__main__":
    main()
