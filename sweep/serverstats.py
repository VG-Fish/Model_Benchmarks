"""Server-side measurements for a running vLLM launched by sweep/serve_lib.sh.

  metrics_snapshot(base_url)        Prometheus /metrics -> {series: value}
  spec_decode(before, after)        speculative-decoding counter deltas and mean acceptance length
  fp4_kernel_lines(server_log)      the log lines naming the FP4 GEMM / MoE kernel (NVFP4 checks)
  serving_mem(server_dir, t0, t1)   node memory footprint (GiB) while serving, from mem_samples.csv
  server_info(server_dir)           server.json written by sweep_serve_wait

Mean acceptance length follows vLLM's own log line: 1 + accepted / drafts (bonus token included).
"""
from __future__ import annotations

import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPEC = ("vllm:spec_decode_num_drafts", "vllm:spec_decode_num_draft_tokens",
        "vllm:spec_decode_num_accepted_tokens")
PER_POS = "vllm:spec_decode_num_accepted_tokens_per_pos"
OTHER_COUNTERS = ("vllm:num_preemptions", "vllm:prompt_tokens", "vllm:generation_tokens",
                  "vllm:request_success")
LINE_RE = re.compile(r"^([a-zA-Z_:][\w:]*)(\{[^}]*\})?\s+([-+0-9.eEinfNa]+)")
FP4_RE = re.compile(r"fp4", re.I)
NVFP4_GEMM_RE = re.compile(r"Using \S+ for NVFP4 GEMM")   # phase0: the line naming the FP4 kernel
KERNEL_RE = re.compile(r"kernel|backend|using|marlin|cutlass|flashinfer|cudnn|gemm|linear method|moe", re.I)


def root_url(base_url: str) -> str:
    return base_url.rstrip("/").removesuffix("/v1")


def get_json(url: str, timeout: float = 10.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def parse_prometheus(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = LINE_RE.match(line)
        if m:
            try:
                out[m[1] + (m[2] or "")] = float(m[3])
            except ValueError:
                pass
    return out


def metrics_snapshot(base_url: str, timeout: float = 10.0) -> dict[str, float]:
    try:
        with urllib.request.urlopen(root_url(base_url) + "/metrics", timeout=timeout) as r:
            return parse_prometheus(r.read().decode(errors="replace"))
    except Exception as e:  # noqa: BLE001
        print(f"[serverstats] /metrics failed: {e}", file=sys.stderr)
        return {}


def counter(snap: dict[str, float], name: str) -> float:
    """Sum a counter over its label sets (vLLM v1 exports `<name>_total`)."""
    tot = 0.0
    for key, v in snap.items():
        base = key.split("{", 1)[0]
        if base in (name, name + "_total"):
            tot += v
    return tot


def per_position(snap: dict[str, float]) -> dict[int, float]:
    out: dict[int, float] = {}
    for key, v in snap.items():
        if key.split("{", 1)[0] in (PER_POS, PER_POS + "_total"):
            m = re.search(r'position="(\d+)"', key)
            if m:
                out[int(m[1])] = out.get(int(m[1]), 0.0) + v
    return out


def compact(snap: dict[str, float]) -> dict:
    """The counters worth keeping in run_meta.json."""
    d = {n.removeprefix("vllm:"): counter(snap, n) for n in SPEC + OTHER_COUNTERS}
    d["accepted_per_pos"] = {str(k): v for k, v in sorted(per_position(snap).items())}
    return d


def spec_decode(before: dict, after: dict) -> dict:
    """Deltas between two compact() snapshots and the mean acceptance length over that window."""
    delta = {k: after.get(k, 0) - before.get(k, 0) for k in after if k != "accepted_per_pos"}
    drafts = delta.get("spec_decode_num_drafts", 0)
    acc = delta.get("spec_decode_num_accepted_tokens", 0)
    dtoks = delta.get("spec_decode_num_draft_tokens", 0)
    pos_b, pos_a = before.get("accepted_per_pos", {}), after.get("accepted_per_pos", {})
    per_pos = [(pos_a.get(p, 0) - pos_b.get(p, 0)) / drafts for p in sorted(pos_a, key=int)] if drafts else []
    return {
        "delta": delta,
        "mtp_mean_accept_len": round(1 + acc / drafts, 4) if drafts else None,
        "mtp_draft_accept_rate": round(acc / dtoks, 4) if dtoks else None,
        "mtp_accept_rate_per_pos": [round(x, 4) for x in per_pos],
    }


def fp4_kernel_lines(log_path: Path | str, limit: int = 12) -> list[str]:
    p = Path(log_path)
    if not p.exists():
        return []
    seen, out = set(), []
    with p.open(errors="replace") as f:
        for line in f:
            if FP4_RE.search(line) and KERNEL_RE.search(line):
                msg = re.sub(r"^.*?\]\s*", "", line.strip())  # drop "(EngineCore pid=..) INFO mm-dd hh:mm:ss [file:line]"
                if msg not in seen:
                    seen.add(msg)
                    out.append(line.strip()[:400])
                    if len(out) >= limit:
                        break
    # the "Using <X> for NVFP4 GEMM" line first, so fp4_kernel_lines[0] is the kernel choice
    return sorted(out, key=lambda ln: not NVFP4_GEMM_RE.search(ln))


def server_info(server_dir: Path | str | None) -> dict:
    if not server_dir:
        return {}
    p = Path(server_dir) / "server.json"
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def serving_mem(server_dir: Path | str | None, t0: float, t1: float) -> dict:
    """Footprint over [t0, t1] from the job's mem_samples.csv: peak sys_used minus the idle level
    measured before vLLM launched (GB10 is unified memory, so this is the node-level cost)."""
    if not server_dir:
        return {"error": "no server dir"}
    sd = Path(server_dir)
    sys.path.insert(0, str(ROOT / "quant_qlora" / "quant_compare"))
    try:
        from collect_run import mem_samples  # noqa: E402
    except ImportError as e:
        return {"error": f"collect_run import failed: {e}"}
    info = server_info(sd)
    m = mem_samples(sd / "mem_samples.csv", info.get("t_launch"), t0, t1)
    if "error" in m:
        return m
    m.pop("series", None)
    m.pop("smi_raw_examples", None)
    return {"serving_mem_gib": m.get("footprint_peak_bench_gib"),
            "footprint_at_run_start_gib": m.get("footprint_at_ready_gib"),
            "footprint_peak_before_run_gib": m.get("footprint_peak_startup_gib"),  # launch -> t0
            "sys_used_idle_gib": m.get("sys_used_idle_gib"),
            "mem_total_gib": m.get("mem_total_gib"),
            "vllm_rss_peak_gib": m.get("vllm_rss_peak_gib")}


def server_meta(server_dir: Path | str) -> dict:
    """Whole-launch summary (startup, weights, KV, memory, FP4 kernel) -> server_meta.json."""
    sd = Path(server_dir)
    sys.path.insert(0, str(ROOT / "quant_qlora" / "quant_compare"))
    from collect_run import mem_samples, parse_log  # noqa: E402
    info = server_info(sd)
    log = parse_log(sd / "vllm_server.log")
    text = (sd / "vllm_server.log").read_text(errors="replace") if (sd / "vllm_server.log").exists() else ""
    mem = mem_samples(sd / "mem_samples.csv", info.get("t_launch"), info.get("t_ready"), None)
    if isinstance(mem, dict):
        mem.pop("series", None)
    res = {
        **info,
        "startup_s": round(info["t_ready"] - info["t_launch"], 1) if info.get("t_ready") else None,
        "vllm_log": {k: v for k, v in log.items() if k not in ("key_lines", "tail")},
        "spec_decode_log": re.findall(r"SpecDecoding metrics: [^\n]*", text)[-3:],
        "warnings": [ln for ln in log.get("key_lines", []) if re.search(r"WARNING|ERROR|Traceback", ln)][:30],
        "fp4_kernel_lines": fp4_kernel_lines(sd / "vllm_server.log"),
        "mem": mem,
        "serve_args": (sd / "serve_args.txt").read_text().splitlines() if (sd / "serve_args.txt").exists() else None,
    }
    (sd / "server_meta.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="write <server_dir>/server_meta.json")
    ap.add_argument("server_dir")
    r = server_meta(ap.parse_args().server_dir)
    lg = r["vllm_log"]
    print(json.dumps({"ckpt_key": r.get("ckpt_key"), "k": r.get("k"), "ready": r.get("ready"),
                      "startup_s": r["startup_s"],
                      "weights_gib": lg.get("model_loading", {}).get("weights_gib"),
                      "kv_tokens": lg.get("kv_tokens", {}).get("tokens"),
                      "footprint_at_ready_gib": (r["mem"] or {}).get("footprint_at_ready_gib"),
                      "fp4_kernel_lines": r["fp4_kernel_lines"][:3]}, indent=1))
