#!/usr/bin/env python3
"""Sample memory once per --interval seconds into a CSV until killed.

GB10 has 128 GB of unified LPDDR5X shared by CPU and GPU, so nvidia-smi's device memory
fields are N/A. We record several independent views and compare them afterwards:
  sys_used_gib     MemTotal - MemAvailable from /proc/meminfo (whole node; GPU allocations
                   come out of system RAM on GB10, page cache is excluded because it is
                   reclaimable and counted in MemAvailable)
  cached_gib       page cache (Cached) - shows the safetensors files being read
  vllm_rss_gib     summed RSS of this user's processes whose cmdline mentions vllm
  smi_apps_mib     summed nvidia-smi --query-compute-apps used_memory (if the driver reports it)
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import time

import psutil

GiB = 1024 ** 3


def meminfo() -> dict:
    d = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            d[k] = int(v.split()[0]) * 1024
    return d


def vllm_rss(me: int) -> tuple[int, int]:
    total, n = 0, 0
    user = psutil.Process(me).username()
    for p in psutil.process_iter(["pid", "username", "cmdline", "name"]):
        try:
            if p.info["pid"] == me or p.info["username"] != user:
                continue
            cmd = " ".join(p.info["cmdline"] or []) + " " + (p.info["name"] or "")
            if "vllm" in cmd.lower() and "mem_sampler" not in cmd:
                total += p.memory_info().rss
                n += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return total, n


def smi_apps() -> tuple[str, str]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return "", f"err:{e}"
    vals = []
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 2:
            vals.append(parts[1])
    nums = [float(v) for v in vals if v.replace(".", "", 1).isdigit()]
    return (f"{sum(nums):.0f}" if nums else ""), ";".join(out.splitlines())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--smi-every", type=int, default=5, help="query nvidia-smi every N samples")
    args = ap.parse_args()
    me = os.getpid()
    fields = ["epoch", "mem_total_gib", "mem_avail_gib", "sys_used_gib", "cached_gib",
              "vllm_rss_gib", "vllm_nproc", "smi_apps_mib", "smi_raw"]
    i = 0
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields)
        while True:
            m = meminfo()
            rss, n = vllm_rss(me)
            smi_sum, smi_raw = ("", "")
            if i % args.smi_every == 0:
                smi_sum, smi_raw = smi_apps()
            w.writerow([f"{time.time():.2f}", f"{m['MemTotal']/GiB:.3f}", f"{m['MemAvailable']/GiB:.3f}",
                        f"{(m['MemTotal']-m['MemAvailable'])/GiB:.3f}", f"{m.get('Cached', 0)/GiB:.3f}",
                        f"{rss/GiB:.3f}", n, smi_sum, smi_raw])
            f.flush()
            i += 1
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
