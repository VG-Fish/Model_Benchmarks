#!/usr/bin/env python3
"""Reshard a safetensors checkpoint into <= --max-gib shards (same tensor names, dtypes, values)
and copy the config/tokenizer files, so vLLM's `--safetensors-load-strategy eager` (needed on
GB10, see deployment_note.md) never holds more than one small shard in CPU RAM.

Why: eager reads a whole shard into memory (plus deserialised copies) on top of the GPU weights,
and on GB10 both live in the same 128 GB pool. gemma-4-31B-it's first shard is 46 GiB, which
would need ~58 GiB GPU weights + ~93 GiB CPU transient > 124 GiB total.

Usage (login node, no GPU):
  HF_HUB_OFFLINE=1 ./ctr python quant_qlora/quant_compare/reshard.py \
      google/gemma-4-31B-it /home/gopal21/.cache/task4_reshard/gemma-4-31B-it
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

COPY = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
        "chat_template.jinja", "processor_config.json", "special_tokens_map.json", "README.md"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--max-gib", type=float, default=4.0)
    args = ap.parse_args()
    src = Path(snapshot_download(args.model, local_files_only=True))
    dst = Path(args.out)
    dst.mkdir(parents=True, exist_ok=True)
    limit = int(args.max_gib * 2**30)
    index = json.loads((src / "model.safetensors.index.json").read_text())
    files = sorted(set(index["weight_map"].values()))
    t0 = time.time()
    shards: list[list[str]] = []
    cur: dict[str, torch.Tensor] = {}
    cur_bytes = 0
    n_written = 0
    total = 0
    tmp_names: list[Path] = []

    def flush():
        nonlocal cur, cur_bytes, n_written
        if not cur:
            return
        n_written += 1
        p = dst / f"tmp-{n_written:05d}.safetensors"
        save_file(cur, str(p), metadata={"format": "pt"})
        shards.append(list(cur))
        tmp_names.append(p)
        print(f"  shard {n_written}: {len(cur)} tensors, {cur_bytes / 2**30:.2f} GiB, {time.time() - t0:.0f}s", flush=True)
        cur, cur_bytes = {}, 0

    for fname in files:
        with safe_open(str(src / fname), framework="pt", device="cpu") as f:
            for k in f.keys():
                t = f.get_tensor(k).clone()
                nb = t.numel() * t.element_size()
                if cur and cur_bytes + nb > limit:
                    flush()
                cur[k] = t
                cur_bytes += nb
                total += nb
    flush()
    n = len(shards)
    weight_map = {}
    for i, (p, names) in enumerate(zip(tmp_names, shards), 1):
        final = dst / f"model-{i:05d}-of-{n:05d}.safetensors"
        p.rename(final)
        for k in names:
            weight_map[k] = final.name
    (dst / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total, "resharded_from": args.model, "source_snapshot": str(src)},
         "weight_map": dict(sorted(weight_map.items()))}, indent=2))
    for c in COPY:
        if (src / c).exists():
            shutil.copy(src / c, dst / c)

    # verify: same tensor set, same total bytes, a few tensors bit-identical
    assert set(weight_map) == set(index["weight_map"]), "tensor name set differs"
    sample = sorted(weight_map)[:: max(1, len(weight_map) // 8)]
    for k in sample:
        with safe_open(str(src / index["weight_map"][k]), "pt") as a, safe_open(str(dst / weight_map[k]), "pt") as b:
            assert torch.equal(a.get_tensor(k), b.get_tensor(k)), k
    print(f"done: {len(weight_map)} tensors, {total / 2**30:.2f} GiB in {n} shards, verified {len(sample)} tensors, "
          f"{time.time() - t0:.0f}s -> {dst}", flush=True)


if __name__ == "__main__":
    main()
