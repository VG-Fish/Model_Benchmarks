#!/usr/bin/env python3
"""Drop the page cache of model files, then print a safe --gpu-memory-utilization for vLLM.

On GB10, cudaMemGetInfo counts page cache as used memory, and vLLM 0.30 refuses to start when
free < util x total even with --kv-cache-memory-bytes pinned (quant_compare/deployment_note.md §3 D).
Right after quantize.py has read the bf16 shards and written the new ones, ~30-80 GB of page cache can
sit in the pool. This flushes (fsync) and drops (POSIX_FADV_DONTNEED) the cached pages of every file
under the given dirs / HF ids, then prints min(0.85, (cuda_free - margin) / total) on the last line.
The margin (DROPCACHE_MARGIN_GIB, default 6) covers free memory that drifts down between this reading
and vLLM's own startup check (job 846 lost 3.7 GiB in that gap with a 2 GiB margin).

    ./ctr python dropcache.py <dir|file|HF id> ...
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def files_of(arg: str) -> list[Path]:
    p = Path(arg)
    if not p.exists() and "/" in arg:  # HF id -> cached snapshot (refs/main)
        from huggingface_hub.constants import HF_HUB_CACHE
        repo = Path(HF_HUB_CACHE) / ("models--" + arg.replace("/", "--"))
        try:
            p = repo / "snapshots" / (repo / "refs" / "main").read_text().strip()
        except OSError:
            return []
    if p.is_file():
        return [p]
    return [f for f in p.rglob("*") if f.is_file()] if p.is_dir() else []


def drop(path: Path) -> int:
    real = os.path.realpath(path)
    try:
        fd = os.open(real, os.O_RDONLY)
    except OSError:
        return 0
    try:
        try:
            os.fsync(fd)
        except OSError:
            pass
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        return os.fstat(fd).st_size
    finally:
        os.close(fd)


def main() -> None:
    n = sum(drop(f) for a in sys.argv[1:] for f in files_of(a))
    util = 0.85
    try:
        import torch
        free, total = torch.cuda.mem_get_info()
        margin = float(os.environ.get("DROPCACHE_MARGIN_GIB", "6")) * 2**30
        util = min(0.85, (free - margin) / total)
        print(f"dropcache: {n / 2**30:.1f} GiB of files dropped; cuda free {free / 2**30:.1f}/"
              f"{total / 2**30:.1f} GiB", file=sys.stderr)
    except Exception as e:  # noqa: BLE001
        print(f"dropcache: no CUDA reading ({e})", file=sys.stderr)
    print(f"{max(0.3, int(util * 100) / 100):.2f}")


if __name__ == "__main__":
    main()
