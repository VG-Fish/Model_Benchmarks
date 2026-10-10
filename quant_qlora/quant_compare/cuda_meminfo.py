#!/usr/bin/env python3
"""One-shot memory snapshot as JSON: torch.cuda.mem_get_info (cudaMemGetInfo, device-wide)
plus /proc/meminfo and nvidia-smi. Run before the server starts, once it is ready, and after
the benchmark; the free-memory drop between snapshots is the server's footprint as CUDA sees it.
(The probe itself creates a CUDA context of a few hundred MiB, identical in every snapshot.)"""
from __future__ import annotations

import json
import subprocess
import sys
import time

GiB = 1024 ** 3
out: dict = {"epoch": time.time(), "label": sys.argv[1] if len(sys.argv) > 1 else ""}
with open("/proc/meminfo") as f:
    mi = {l.split(":")[0]: int(l.split()[1]) * 1024 for l in f}
out["proc_meminfo_gib"] = {k: round(mi[k] / GiB, 3) for k in ("MemTotal", "MemFree", "MemAvailable", "Cached")}
try:
    import torch
    free, total = torch.cuda.mem_get_info()
    out["cuda_free_gib"] = round(free / GiB, 3)
    out["cuda_total_gib"] = round(total / GiB, 3)
    out["cuda_used_gib"] = round((total - free) / GiB, 3)
    out["device"] = torch.cuda.get_device_name(0)
    out["capability"] = list(torch.cuda.get_device_capability(0))
except Exception as e:  # noqa: BLE001
    out["cuda_error"] = repr(e)
for q in ("memory.total,memory.used,memory.free", "name,driver_version"):
    try:
        out[f"smi_{q.split(',')[0]}"] = subprocess.run(
            ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True,
            text=True, timeout=20).stdout.strip()
    except Exception as e:  # noqa: BLE001
        out[f"smi_{q.split(',')[0]}"] = repr(e)
print(json.dumps(out))
