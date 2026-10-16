"""Check a shard-wise merge (serving/merge_adapter.py) against PEFT's own merge_and_unload.

    # compare a merged checkpoint with PEFT (loads the bf16 base on the CPU, ~2x its size in RAM)
    ./ctr python quant_qlora/qlora/verify_merge.py --base ukisai/Swift-1.5-Ornith-9B \
        --adapter <adapter dir> --merged <ckpt dir>

    # make a random (non-zero) adapter to test the merge without training
    ./ctr python quant_qlora/qlora/verify_merge.py --base ... --make-random-adapter <dir> [--rank 16 --alpha 32]

Checks, written to <merged>/verify_merge.json; exits 1 on any failure:
  * every LoRA-targeted weight: merged tensor vs PEFT merge_and_unload (max abs diff, max diff in
    bf16 ulps, fraction bit-identical); pass if every element is within 1 bf16 ulp
  * every other language-model / vision tensor transformers loads: bit-identical to PEFT's
  * every `mtp.*` tensor: raw bytes identical to the source shard (transformers never loads them)
  * same tensor names, dtypes and shapes as the source checkpoint
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "serving"))
from merge_adapter import load_adapter, resolve_dir, shard_map, st_header  # noqa: E402


def load_base_cpu(base: Path):
    from transformers import AutoModelForImageTextToText

    return AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16, device_map={"": "cpu"})


def make_random_adapter(base: Path, out: Path, rank: int, alpha: int, rslora: bool, seed: int = 0):
    from peft import LoraConfig, get_peft_model

    from common import TARGET_MODULES_REGEX

    torch.manual_seed(seed)
    model = load_base_cpu(base)
    cfg = LoraConfig(r=rank, lora_alpha=alpha, target_modules=TARGET_MODULES_REGEX, use_rslora=rslora,
                     task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n:  # default init leaves B = 0 (no-op adapter); give it trained-like magnitude
                p.normal_(0.0, 2e-3)
    model.save_pretrained(out)
    print(f"[verify] random adapter (r={rank}, alpha={alpha}, rslora={rslora}) saved to {out}")


def bf16_ulps(diff: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """|diff| in units of the bf16 spacing at |ref| (8 mantissa bits incl. implicit)."""
    a = ref.float().abs().clamp_min(torch.finfo(torch.bfloat16).tiny)
    spacing = torch.pow(2.0, torch.floor(torch.log2(a)) - 7)
    return diff.float().abs() / spacing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--merged", default=None)
    ap.add_argument("--make-random-adapter", default=None, metavar="DIR")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--rslora", action="store_true")
    args = ap.parse_args()
    base = resolve_dir(args.base)
    if args.make_random_adapter:
        make_random_adapter(base, Path(args.make_random_adapter), args.rank, args.alpha, args.rslora)
        return
    assert args.adapter and args.merged, "--adapter and --merged are required"
    merged_dir = Path(args.merged)
    t0 = time.perf_counter()
    report: dict = {"base": str(base), "adapter": args.adapter, "merged": str(merged_dir)}
    ok = True

    # 1) structure + mtp bytes, from the safetensors headers (no model load)
    src_map, out_map = shard_map(base), shard_map(merged_dir)
    report["same_tensor_names"] = src_map.keys() == out_map.keys()
    ok &= report["same_tensor_names"]
    src_h, out_h = {}, {}
    for shard in set(src_map.values()):
        src_h.update({k: (shard, *v) for k, v in st_header(base / shard).items()})
    for shard in set(out_map.values()):
        out_h.update({k: (shard, *v) for k, v in st_header(merged_dir / shard).items()})
    shape_dtype_bad = []
    for k in src_h:
        if k in out_h and (src_h[k][1] != out_h[k][1] or src_h[k][3] - src_h[k][2] != out_h[k][3] - out_h[k][2]):
            shape_dtype_bad.append(k)
    report["dtype_or_size_mismatch"] = shape_dtype_bad[:10]
    ok &= not shape_dtype_bad
    mtp_keys = sorted(k for k in src_h if k.startswith("mtp."))
    mtp_bad = []
    for k in mtp_keys:
        (s_sh, _, s0, s1), (o_sh, _, o0, o1) = src_h[k], out_h[k]
        with open(base / s_sh, "rb") as fs, open(merged_dir / o_sh, "rb") as fo:
            fs.seek(s0)
            fo.seek(o0)
            if fs.read(s1 - s0) != fo.read(o1 - o0):
                mtp_bad.append(k)
    report["mtp"] = {"n_tensors": len(mtp_keys), "n_byte_identical": len(mtp_keys) - len(mtp_bad),
                     "mismatch": mtp_bad[:10]}
    ok &= not mtp_bad and len(mtp_keys) > 0
    print(f"[verify] structure ok={report['same_tensor_names'] and not shape_dtype_bad}; "
          f"mtp {report['mtp']['n_byte_identical']}/{len(mtp_keys)} byte-identical", flush=True)

    # 2) PEFT reference merge
    from peft import PeftModel
    from safetensors import safe_open

    _, lora = load_adapter(Path(args.adapter))
    model = load_base_cpu(base)
    model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
    ref = model.merge_and_unload().state_dict()
    report["peft_load_merge_s"] = round(time.perf_counter() - t0, 1)
    handles = {s: safe_open(merged_dir / s, "pt") for s in set(out_map.values())}

    worst = {"max_abs_diff": 0.0, "max_ulps": 0.0, "key": None}
    n_el, n_eq, n_targets, missing = 0, 0, 0, []
    for k in sorted(lora):
        if k not in ref:
            missing.append(k)
            continue
        mine = handles[out_map[k]].get_tensor(k)
        theirs = ref[k]
        d = (mine.float() - theirs.float())
        mad = d.abs().max().item()
        ulps = bf16_ulps(d, theirs).max().item()
        n_el += d.numel()
        n_eq += int((mine == theirs).sum())
        n_targets += 1
        if ulps > worst["max_ulps"] or (ulps == worst["max_ulps"] and mad > worst["max_abs_diff"]):
            worst = {"max_abs_diff": mad, "max_ulps": ulps, "key": k}
    report["targeted"] = {"n_weights": n_targets, "missing_in_peft_state_dict": missing[:10],
                          "fraction_bit_identical": round(n_eq / max(1, n_el), 8), **worst}
    ok &= not missing and n_targets == len(lora) and worst["max_ulps"] <= 1.0

    others_bad, n_others = [], 0
    for k, t in ref.items():
        if k in lora or k not in out_map:
            continue
        n_others += 1
        if not torch.equal(handles[out_map[k]].get_tensor(k), t):
            others_bad.append(k)
    unloaded = sorted(k for k in out_map if k not in ref)
    report["untargeted"] = {"n_compared": n_others, "n_not_identical": len(others_bad), "examples": others_bad[:5],
                            "n_not_loaded_by_transformers": len(unloaded),
                            "not_loaded_prefixes": sorted({k.split(".")[0] for k in unloaded})}
    ok &= not others_bad
    report["ok"] = bool(ok)
    report["total_s"] = round(time.perf_counter() - t0, 1)
    (merged_dir / "verify_merge.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
