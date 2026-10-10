#!/usr/bin/env python3
"""Fold one run directory (written by serve_bench.sbatch) into results/<variant>.json:
run metadata, the exact serve command, startup time, checkpoint size on disk, memory from
every source (vLLM log, cudaMemGetInfo snapshots, /proc/meminfo sampler, process RSS,
nvidia-smi), the client's per-request records with verbatim answers, and key log lines.
Safe to re-run on the login node; it only reads what exists."""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path

HF_HUB = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"


def read_env(p: Path) -> dict:
    d = {}
    if p.exists():
        for line in p.read_text().splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                d[k] = v
    return d


def jload(p: Path):
    try:
        return json.loads(p.read_text())
    except Exception:  # noqa: BLE001
        return None


def disk_size(model: str) -> dict:
    snap_root = HF_HUB / ("models--" + model.replace("/", "--")) / "snapshots"
    snaps = sorted(snap_root.glob("*")) if snap_root.exists() else []
    if not snaps:
        return {"error": f"no snapshot under {snap_root}"}
    snap = snaps[-1]
    files = {f.name: f.resolve().stat().st_size for f in snap.iterdir() if f.is_file()}
    weights = sum(v for k, v in files.items() if k.endswith(".safetensors"))
    return {"snapshot": str(snap), "weights_bytes": weights, "weights_gib": round(weights / 2**30, 2),
            "weights_gb": round(weights / 1e9, 2), "total_bytes": sum(files.values()),
            "n_safetensors": sum(k.endswith(".safetensors") for k in files)}


PATTERNS = {
    "model_loading": (r"Model loading took ([\d.]+) GiB memory and ([\d.]+) seconds", ("weights_gib", "load_s")),
    "loading_weights": (r"Loading weights took ([\d.]+) seconds", ("s",)),
    "kv_reserved": (r"Initial free memory ([\d.]+) GiB, reserved ([\d.]+) GiB memory for KV Cache",
                    ("initial_free_gib", "kv_reserved_gib")),
    "available_kv": (r"Available KV cache memory: ([\d.]+) GiB", ("gib",)),
    "kv_tokens": (r"GPU KV cache size: ([\d,]+) tokens", ("tokens",)),
    "max_concurrency": (r"Maximum concurrency for ([\d,]+) tokens per request: ([\d.]+)x", ("tokens", "x")),
    "graph_capture": (r"Graph capturing finished in ([\d.]+) secs?, took ([\d.\-]+) GiB", ("s", "gib")),
    "torch_compile": (r"torch\.compile (?:takes|took) ([\d.]+) s in total", ("s",)),
    "init_engine": (r"init engine \(profile, create kv cache, warmup model\) took ([\d.]+) s", ("s",)),
    "cuda_graph_pool": (r"CUDA graph pool memory: ([\d.]+) GiB \(actual\)", ("gib",)),
}
INTERESTING = re.compile(
    r"GiB|KV cache|took|takes|kernel|Kernel|Marlin|marlin|compressed|quantiz|Quantiz|attention backend|"
    r"Attention|backend|language.model.only|vision|Skipping|skip|dtype|max_model_len|chat template|"
    r"generation config|sampling param|WARNING|Error|ERROR|Traceback|startup complete|sm_|capability|"
    r"[Pp]refix caching|chunked", re.I)


def parse_log(p: Path) -> dict:
    if not p.exists():
        return {"error": "no log"}
    text = p.read_text(errors="replace")
    out: dict = {}
    for key, (pat, names) in PATTERNS.items():
        ms = re.findall(pat, text)
        if ms:
            m = ms[-1] if isinstance(ms[-1], tuple) else (ms[-1],)
            vals = {}
            for n, v in zip(names, m):
                try:
                    vals[n] = float(v.replace(",", ""))
                except ValueError:
                    vals[n] = v
            out[key] = vals
    lines = [l for l in text.splitlines() if INTERESTING.search(l)]
    # drop the per-request access-log noise
    lines = [l for l in lines if "POST /v1/chat" not in l and "GET /health" not in l]
    out["key_lines"] = lines[:250]
    out["log_bytes"] = len(text)
    out["tail"] = text.splitlines()[-40:]
    return out


def mem_samples(p: Path, t_launch: float | None, t_ready: float | None, t_end: float | None) -> dict:
    if not p.exists():
        return {"error": "no samples"}
    rows = list(csv.DictReader(p.open()))
    if not rows:
        return {"error": "empty"}
    def f(r, k):
        try:
            return float(r[k])
        except (ValueError, KeyError):
            return None
    t = [float(r["epoch"]) for r in rows]
    used = [f(r, "sys_used_gib") for r in rows]
    rss = [f(r, "vllm_rss_gib") for r in rows]
    cached = [f(r, "cached_gib") for r in rows]
    smi = [f(r, "smi_apps_mib") for r in rows]
    pre = [u for ti, u in zip(t, used) if t_launch is None or ti < t_launch] or used[:1]
    idle = min(pre)
    def window(series, a, b):
        return [v for ti, v in zip(t, series) if v is not None and (a is None or ti >= a) and (b is None or ti <= b)]
    def at(series, when):
        idx = [i for i in range(len(t)) if series[i] is not None]
        if when is None or not idx:
            return None
        best = min(idx, key=lambda i: abs(t[i] - when))
        return series[best]
    res = {
        "n_samples": len(rows), "interval_s": round((t[-1] - t[0]) / max(1, len(t) - 1), 2),
        "mem_total_gib": f(rows[0], "mem_total_gib"),
        "sys_used_idle_gib": idle,
        "sys_used_at_ready_gib": at(used, t_ready),
        "sys_used_peak_startup_gib": max(window(used, t_launch, t_ready) or [0]),
        "sys_used_peak_bench_gib": max(window(used, t_ready, t_end) or [0]),
        "sys_used_peak_gib": max(u for u in used if u is not None),
        "vllm_rss_at_ready_gib": at(rss, t_ready),
        "vllm_rss_peak_gib": max((v for v in rss if v is not None), default=None),
        "page_cache_peak_gib": max((v for v in cached if v is not None), default=None),
        "smi_apps_peak_mib": max((v for v in smi if v is not None), default=None),
        "smi_apps_at_ready_mib": at(smi, t_ready),
        "smi_raw_examples": sorted({r["smi_raw"] for r in rows if r.get("smi_raw")})[:5],
    }
    for k in ("sys_used_at_ready_gib", "sys_used_peak_startup_gib", "sys_used_peak_bench_gib", "sys_used_peak_gib"):
        if res[k] is not None:
            res[k.replace("sys_used", "footprint")] = round(res[k] - idle, 2)
    # compact time series for plotting (every 5th sample)
    res["series"] = [[round(t[i] - (t_launch or t[0]), 1), used[i], rss[i], cached[i]] for i in range(0, len(t), 5)]
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    run = Path(args.run)
    meta = read_env(run / "run_meta.env")
    num = lambda k: float(meta[k]) if meta.get(k) else None  # noqa: E731
    t_launch, t_ready, t_end = num("t_launch"), num("t_ready"), num("t_client_end")
    cmd = (run / "serve_cmd.txt").read_text().strip() if (run / "serve_cmd.txt").exists() else None
    client = jload(run / "client_raw.json") or {}
    out = {
        "variant": meta.get("variant"), "model": meta.get("model"), "run_dir": str(run),
        "job_id": meta.get("job_id"), "node": meta.get("node"),
        "serve_cmd": cmd, "extra_serve_args": meta.get("extra_serve_args"),
        "startup": {"ready": meta.get("ready") == "1",
                    "launch_to_health_s": round(t_ready - t_launch, 1) if t_launch and t_ready else None,
                    "compile_cache": f"cold (fresh VLLM_CACHE_ROOT={meta.get('vllm_cache_root')})"},
        "disk": disk_size(meta.get("model", "")) if meta.get("model") else None,
        "vllm_log": parse_log(run / "vllm_server.log"),
        "cuda_meminfo": {k: jload(run / f"meminfo_{k}.json") for k in ("before", "ready", "after")},
        "mem_sampler": mem_samples(run / "mem_samples.csv", t_launch, t_ready, t_end),
        "client": client,
    }
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    s = out["startup"]
    print(f"wrote {args.out}: ready={s['ready']} startup={s['launch_to_health_s']}s "
          f"phases={list(client.get('phases', {}))}")


if __name__ == "__main__":
    main()
