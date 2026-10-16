"""vLLM command line for one sweep server: checkpoint key x MTP depth (+ tool-calling flags).

The sweep's fixed flags are identical for every launch (loadgen/serve_loadgen.sbatch, plus the
sweep's choices); only the model path, served name, port, reasoning parser, MTP depth and the
optional tool-calling flags differ.

  python -m sweep.serve args KEY K --port P [--tools] [--extra "..."]   one argument per line
  python -m sweep.serve env KEY                                         shell assignments
"""
from __future__ import annotations

import argparse
import json
import shlex

from sweep.registry import MTP_DEPTHS, resolve

MAX_MODEL_LEN = 16384      # prompt + 8,192-token cap8k thinking + answer; memory is set by KV_BYTES
KV_BYTES = "32G"           # fixed KV pool so serving memory compares across checkpoints
GPU_UTIL = 0.85            # GB10 workaround D; serve_lib.sh passes a lower one from dropcache.py
                           # when page cache still holds memory (only vLLM's startup free check)
FIXED_FLAGS = [
    "--max-model-len", str(MAX_MODEL_LEN),
    "--language-model-only",
    "--kv-cache-memory-bytes", KV_BYTES,
    "--safetensors-load-strategy", "eager",   # GB10 workaround B
    "--no-enable-prefix-caching",             # measure real prefill (plan: prefix caching off)
    "--seed", "0",
]


def speculative_config(k: int) -> str | None:
    if k not in MTP_DEPTHS:
        raise ValueError(f"MTP depth {k} not in {MTP_DEPTHS}")
    return json.dumps({"method": "mtp", "num_speculative_tokens": k}, separators=(",", ":")) if k else None


def serve_args(key: str, k: int, port: int, tools: bool = False, tool_parser: str | None = None,
               extra: str | list[str] | None = None, host: str = "127.0.0.1",
               gpu_util: float = GPU_UTIL) -> list[str]:
    """Everything after `vllm serve`: the model path first, then flags."""
    ck = resolve(key)
    m = ck.info
    args = [ck.path, "--served-model-name", key, "--host", host, "--port", str(port),
            *FIXED_FLAGS, "--gpu-memory-utilization", f"{min(gpu_util, GPU_UTIL):.2f}",
            "--reasoning-parser", m.reasoning_parser]
    spec = speculative_config(k)
    if spec:
        args += ["--speculative-config", spec]
    if tools:
        flags = list(m.tool_flags)
        if tool_parser and "--tool-call-parser" in flags:      # TOOL_PARSER env override
            flags[flags.index("--tool-call-parser") + 1] = tool_parser
        args += flags
    if extra:
        args += shlex.split(extra) if isinstance(extra, str) else list(extra)
    return args


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("args")
    p.add_argument("key")
    p.add_argument("k", type=int)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--tools", action="store_true")
    p.add_argument("--tool-parser")
    p.add_argument("--extra", default="")
    p.add_argument("--gpu-util", type=float, default=GPU_UTIL)
    p = sub.add_parser("env")
    p.add_argument("key")
    a = ap.parse_args()
    if a.cmd == "args":
        print("\n".join(serve_args(a.key, a.k, a.port, a.tools, a.tool_parser, a.extra, gpu_util=a.gpu_util)))
    else:
        ck = resolve(a.key)
        for k, v in {"MODEL_PATH": ck.path, "MODEL_NAME": ck.model, "FMT": ck.fmt, "TRAIN": ck.train,
                     "CKPT_EXISTS": int(ck.exists), "MOE": int(ck.info.moe), "HF_ID": ck.info.hf_id}.items():
            print(f"{k}={shlex.quote(str(v))}")


if __name__ == "__main__":
    main()
