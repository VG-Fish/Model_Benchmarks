#!/usr/bin/env python3
"""Summarise one serve_loadgen.sbatch run directory (startup, memory, scheduler state) into JSON.

Reuses the vLLM-log and memory-sampler parsers from quant_qlora/quant_compare/collect_run.py so
the numbers mean the same thing as in the Task 4 comparison.
  ./ctr python loadgen/collect_meta.py --run loadgen/runs/<key>-full-<job> --out loadgen/results/meta_<key>.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "quant_qlora" / "quant_compare"))
from collect_run import disk_size, mem_samples, parse_log  # noqa: E402


def read_env(p: Path) -> dict:
    out = {}
    if p.exists():
        for line in p.read_text().splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                out[k] = v
    return out


def num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def poll_summary(p: Path) -> dict:
    """Max of each scheduler gauge over the run, from the 2 s /metrics poll."""
    if not p.exists():
        return {"error": "no poll log"}
    peaks: dict[str, float] = {}
    series: dict[str, list] = {}
    for line in p.read_text(errors="replace").splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        ts, name, val = num(parts[0]), parts[1].split("{")[0].removeprefix("vllm:"), num(parts[-1])
        if ts is None or val is None:
            continue
        peaks[name] = max(peaks.get(name, val), val)
        series.setdefault(name, []).append((round(ts, 1), val))
    return {"peaks": peaks, "series": series}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    run = Path(args.run)
    meta = read_env(run / "run_meta.env")
    t_launch, t_ready, t_end = (num(meta.get(k)) for k in ("t_launch", "t_ready", "t_client_end"))
    log = parse_log(run / "vllm_server.log")
    text = (run / "vllm_server.log").read_text(errors="replace") if (run / "vllm_server.log").exists() else ""
    ver = re.findall(r"vLLM API server version ([\w.+-]+)", text) or re.findall(r"version ([\d.]+\S*)", text)
    backend = re.findall(r"Using (\w+) attention backend|attention backend[^\n]*?(\w+_ATTN\w*)", text)
    res = {
        **meta,
        "startup_s": round(t_ready - t_launch, 1) if t_ready and t_launch else None,
        "vllm_version": ver[0] if ver else None,
        "attention_backend": sorted({a or b for a, b in backend}) if backend else None,
        "gpu": (run / "gpu.txt").read_text().strip() if (run / "gpu.txt").exists() else None,
        "serve_cmd": (run / "serve_cmd.txt").read_text().strip() if (run / "serve_cmd.txt").exists() else None,
        "disk": disk_size(meta.get("model", "")),
        "vllm_log": {k: v for k, v in log.items() if k not in ("key_lines",)},
        "warnings": [l for l in log.get("key_lines", []) if re.search(r"WARNING|ERROR|Error|Traceback", l)][:40],
        "mem_sampler": mem_samples(run / "mem_samples.csv", t_launch, t_ready, t_end),
        "scheduler": poll_summary(run / "metrics_poll.log"),
    }
    Path(args.out).write_text(json.dumps(res, indent=1))
    lg = res["vllm_log"]
    print(json.dumps({
        "key": meta.get("key"), "ready": meta.get("ready"), "startup_s": res["startup_s"],
        "weights_gib": lg.get("model_loading", {}).get("weights_gib"),
        "kv_tokens": lg.get("kv_tokens", {}).get("tokens"),
        "max_concurrency": lg.get("max_concurrency"),
        "peak_used_gib": res["mem_sampler"].get("sys_used_peak_gib") if isinstance(res["mem_sampler"], dict) else None,
        "sched_peaks": res["scheduler"].get("peaks"),
    }, indent=1))


if __name__ == "__main__":
    main()
