"""Shard-wise LoRA merge: fold a PEFT LoRA adapter into a bf16 HF checkpoint one safetensors shard
at a time, and write a sweep checkpoint directory (CONTRACTS.md) that vLLM serves without LoRA.

    ./ctr python quant_qlora/serving/merge_adapter.py --base ukisai/Swift-1.5-Ornith-9B \
        --adapter /scratch/rowdy/gopal21/gb10_sweep/adapters/ornith9b-qlora/adapter \
        --out /scratch/rowdy/gopal21/gb10_sweep/ckpts/ornith9b-bf16-qlora

For every shard of the base: each weight the adapter targets becomes
    W' = bf16( W.float() + scale * (B.float() @ A.float()) ),  scale = alpha/r (alpha/sqrt(r) with rsLoRA)
with r taken from the adapter's own A matrix and alpha from alpha_pattern / lora_alpha, exactly as
PEFT's merge_and_unload computes it. Every other tensor (embeddings, norms, the vision tower, all of
`mtp.*`) is copied unchanged; a shard the adapter does not touch is copied byte for byte. The
shard names and the index stay as in the base, so tensor -> file mapping is identical.
Only one shard (plus one fp32 weight at a time) is in memory: ~5 GB peak for Swift-1.5 shards,
instead of ~2x the bf16 model with a transformers load (which also drops `mtp.*`).

Use the ORIGINAL bf16 base, never an NF4/NVFP4 copy: the adapter was trained against NF4-rounded
weights but is merged into bf16 by design (PLAN.md, QLoRA). Refuses DoRA, LoRA biases,
modules_to_save and any adapter tensor it cannot map onto a base weight.

Also copies config, tokenizer, chat template, generation config, processor configs and licence
files, and writes sweep_meta.json and merge_info.json. Verify against PEFT with
quant_qlora/qlora/verify_merge.py.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import resource
import shutil
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

PEFT_PREFIX = "base_model.model."


def resolve_dir(name_or_path: str) -> Path:
    p = Path(name_or_path).expanduser()
    if p.is_dir():
        return p
    from huggingface_hub import try_to_load_from_cache

    # not snapshot_download(local_files_only=True): it refuses a snapshot with any file missing
    # (Ornith-9B's cache lacks a README banner image)
    cfg = try_to_load_from_cache(name_or_path, "config.json")
    if not isinstance(cfg, str):
        raise SystemExit(f"{name_or_path}: not a local dir and not in the HF cache")
    return Path(cfg).parent


def shard_map(base: Path) -> dict[str, str]:
    """tensor name -> shard file name."""
    idx = base / "model.safetensors.index.json"
    if idx.exists():
        return json.loads(idx.read_text())["weight_map"]
    single = base / "model.safetensors"
    with safe_open(single, "pt") as f:
        return {k: single.name for k in f.keys()}


def _pattern_value(patterns: dict, module: str, default):
    """PEFT's rank_pattern / alpha_pattern lookup: a key matches a module name suffix (regex)."""
    for pat, val in (patterns or {}).items():
        if re.match(rf"(.*\.)?({pat})$", module):
            return val
    return default


def load_adapter(adapter: Path) -> tuple[dict, dict[str, dict]]:
    """Returns (adapter_config, {base weight key: {"A","B","scale","r","alpha"}})."""
    cfg = json.loads((adapter / "adapter_config.json").read_text())
    if cfg.get("peft_type", "LORA") != "LORA":
        raise SystemExit(f"not a LoRA adapter: {cfg.get('peft_type')}")
    for k, bad in (("use_dora", True), ("lora_bias", True), ("fan_in_fan_out", True)):
        if cfg.get(k) == bad:
            raise SystemExit(f"adapter uses {k}={bad}, which this merge does not implement")
    if cfg.get("bias", "none") != "none" or cfg.get("modules_to_save") or cfg.get("trainable_token_indices"):
        raise SystemExit("adapter trains biases / modules_to_save / token indices; not supported")
    files = sorted(adapter.glob("adapter_model*.safetensors"))
    if not files:
        raise SystemExit(f"no adapter_model*.safetensors in {adapter}")
    raw: dict[str, torch.Tensor] = {}
    for f in files:
        with safe_open(f, "pt") as fh:
            for k in fh.keys():
                raw[k] = fh.get_tensor(k)
    mods: dict[str, dict] = defaultdict(dict)
    for k, t in raw.items():
        m = re.fullmatch(r"(.+)\.lora_([AB])(?:\.[^.]+)?\.weight", k)
        if not m or not m.group(1).startswith(PEFT_PREFIX):
            raise SystemExit(f"unexpected adapter tensor {k}")
        mods[m.group(1)[len(PEFT_PREFIX):]][m.group(2)] = t
    out = {}
    for mod, ab in mods.items():
        A, B = ab["A"], ab["B"]
        r = A.shape[0]
        assert B.shape[1] == r, (mod, A.shape, B.shape)
        alpha = _pattern_value(cfg.get("alpha_pattern"), mod, cfg["lora_alpha"])
        scale = alpha / math.sqrt(r) if cfg.get("use_rslora") else alpha / r
        out[mod + ".weight"] = {"A": A, "B": B, "scale": scale, "r": r, "alpha": alpha}
    return cfg, out


def st_header(path: Path) -> dict[str, tuple[str, int, int]]:
    """safetensors header: tensor name -> (dtype, absolute byte start, absolute byte end)."""
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return {k: (v["dtype"], 8 + n + v["data_offsets"][0], 8 + n + v["data_offsets"][1]) for k, v in h.items()}


def drop_cache(path: Path) -> None:
    """Flush a written file and drop its page cache: on GB10 the page cache sits in the same
    memory pool the GPU allocates from, and vLLM's startup check counts it as used."""
    if not hasattr(os, "posix_fadvise"):
        return  # CPU verification on macOS has no Linux page-cache advisory.
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def rss_now_gb() -> float:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024**2
    except OSError:
        pass
    # macOS reports ru_maxrss in bytes, Linux in KiB. This fallback is a peak, not current RSS.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3 if sys.platform == "darwin" else 1024**2)


def parse_key(key: str) -> dict:
    parts = key.split("-")
    return {"model": parts[0], "fmt": parts[1] if len(parts) > 1 else "bf16",
            "train": parts[2] if len(parts) > 2 else "qlora"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="bf16 base: HF id (from the local cache) or local dir")
    ap.add_argument("--adapter", required=True, help="PEFT adapter dir (adapter_config.json + adapter_model.safetensors)")
    ap.add_argument("--out", required=True, help="checkpoint dir, normally /scratch/.../ckpts/<ckpt_key>")
    ap.add_argument("--key", default=None, help="ckpt key for sweep_meta.json (default: the out dir name)")
    ap.add_argument("--train", default=None, help="override the train tag (default: 3rd part of the key)")
    ap.add_argument("--recipe", default=None, help="free-text recipe; default built from the adapter + train_metrics.json")
    ap.add_argument("--notes", default="")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="where B@A is computed")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    t_start = time.perf_counter()
    base = resolve_dir(args.base)
    adapter = Path(args.adapter).expanduser().resolve()
    out = Path(args.out).expanduser()
    if out.resolve() in (base.resolve(), adapter.resolve()):
        raise SystemExit("output must differ from the source checkpoint and adapter directories")
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        raise SystemExit(f"{out} exists and is not empty (use --overwrite)")
    out.mkdir(parents=True, exist_ok=True)
    key = args.key or out.name

    cfg, lora = load_adapter(adapter)
    if any(key.startswith("mtp.") for key in lora):
        raise SystemExit("MTP adapter targets are forbidden: the draft tensors must be copied unchanged")
    wmap = shard_map(base)
    missing = [k for k in lora if k not in wmap]
    if missing:
        raise SystemExit(f"{len(missing)} adapter targets have no base weight, e.g. {missing[:3]}")
    by_shard: dict[str, list[str]] = defaultdict(list)
    for k in lora:
        by_shard[wmap[k]].append(k)

    shards = sorted(set(wmap.values()))
    stats: dict = {"base": str(base), "adapter": str(adapter), "out": str(out), "shards": [],
                   "lora_modules": len(lora), "ranks": sorted({v["r"] for v in lora.values()}),
                   "scales": sorted({round(v["scale"], 6) for v in lora.values()}),
                   "use_rslora": bool(cfg.get("use_rslora"))}
    peak_shard_rss = 0.0
    total_size = 0
    delta_rel = []
    for shard in shards:
        t0 = time.perf_counter()
        src = base / shard
        dst = out / shard
        if shard not in by_shard:
            shutil.copyfile(os.path.realpath(src), dst)
            drop_cache(dst)
            drop_cache(Path(os.path.realpath(src)))
            stats["shards"].append({"file": shard, "merged": 0, "copied": True,
                                    "s": round(time.perf_counter() - t0, 1)})
            continue
        tensors: dict[str, torch.Tensor] = {}
        with safe_open(src, "pt") as f:
            meta = f.metadata() or {"format": "pt"}
            for k in f.keys():
                tensors[k] = f.get_tensor(k)
        for k in by_shard[shard]:
            w = tensors[k]
            e = lora[k]
            A = e["A"].to(args.device, torch.float32)
            B = e["B"].to(args.device, torch.float32)
            delta = (B @ A) * e["scale"]
            assert delta.shape == w.shape, (k, delta.shape, w.shape)
            w32 = w.to(args.device, torch.float32)
            new = (w32 + delta).to(w.dtype).cpu()
            delta_rel.append((delta.norm() / w32.norm()).item())
            tensors[k] = new
            del A, B, delta, w32
        peak_shard_rss = max(peak_shard_rss, rss_now_gb())
        save_file(tensors, dst, metadata=meta)
        del tensors
        drop_cache(dst)
        drop_cache(Path(os.path.realpath(src)))
        stats["shards"].append({"file": shard, "merged": len(by_shard[shard]), "copied": False,
                                "s": round(time.perf_counter() - t0, 1)})
        print(f"[merge] {shard}: {len(by_shard[shard])} weights merged in {stats['shards'][-1]['s']} s, "
              f"rss {rss_now_gb():.1f} GB", flush=True)

    # index: same tensor -> file map as the base, total_size recomputed from the written shards
    weight_map = {}
    for shard in shards:
        for k, (_, start, end) in st_header(out / shard).items():
            weight_map[k] = shard
            total_size += end - start
    assert weight_map.keys() == wmap.keys(), "tensor set changed"
    if (base / "model.safetensors.index.json").exists():
        (out / "model.safetensors.index.json").write_text(json.dumps(
            {"metadata": {"total_size": total_size}, "weight_map": dict(sorted(weight_map.items()))}, indent=2) + "\n")

    # everything else: config, tokenizer, chat template, generation/processor configs, licences
    copied = []
    for f in sorted(base.iterdir()):
        if f.name.endswith(".safetensors") or f.name == "model.safetensors.index.json" or f.name.startswith("."):
            continue
        if f.is_file():
            shutil.copyfile(os.path.realpath(f), out / f.name)
            copied.append(f.name)

    hf_cfg = json.loads((base / "config.json").read_text())
    mtp_layers = (hf_cfg.get("text_config") or hf_cfg).get("mtp_num_hidden_layers", 0)
    n_mtp = sum(1 for k in weight_map if k.startswith("mtp."))
    tm = adapter.parent / "train_metrics.json"
    tinfo = json.loads(tm.read_text()) if tm.exists() else {}
    targs = tinfo.get("args", {})
    recipe = args.recipe or {
        "adapter": str(adapter), "base_mode": targs.get("base_mode", "nf4"),
        "r": cfg["r"], "lora_alpha": cfg["lora_alpha"], "use_rslora": bool(cfg.get("use_rslora")),
        "target_modules": cfg.get("target_modules"),
        "train_data": targs.get("train"), "lr": targs.get("lr"), "epochs": targs.get("epochs"),
        "batch_size": targs.get("batch_size"), "max_seq_len": targs.get("max_seq_len"),
        "optimizer_steps": tinfo.get("train", {}).get("optimizer_steps"),
        "merge": "shard-wise W + alpha/r * B@A in fp32, rounded to bf16; mtp.* copied unchanged",
    }
    kp = parse_key(key)
    meta = {"key": key, "model": kp["model"], "fmt": kp["fmt"], "train": args.train or kp["train"],
            "source": str(args.base), "recipe": recipe, "mtp_layers": mtp_layers,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "notes": args.notes}
    (out / "sweep_meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3 if sys.platform == "darwin" else 1024**2)
    stats.update(copied_files=copied, n_tensors=len(weight_map), n_mtp_tensors=n_mtp, mtp_layers=mtp_layers,
                 delta_rel_norm_mean=round(sum(delta_rel) / max(1, len(delta_rel)), 6),
                 delta_rel_norm_max=round(max(delta_rel, default=0.0), 6),
                 total_s=round(time.perf_counter() - t_start, 1), peak_rss_gb=round(peak, 2),
                 peak_rss_after_shard_load_gb=round(peak_shard_rss, 2),
                 out_bytes=sum(p.stat().st_size for p in out.iterdir() if p.is_file()))
    (out / "merge_info.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps({k: v for k, v in stats.items() if k not in ("shards", "copied_files")}, indent=1), flush=True)
    print(f"[merge] wrote {out} ({n_mtp} mtp.* tensors kept, mtp_layers={mtp_layers})", flush=True)


if __name__ == "__main__":
    main()
