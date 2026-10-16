"""Shared pieces for the QLoRA demo: system prompt, LoRA targets, 4-bit loading, chat formatting.

Imported by train_qlora.py and eval_adapter.py so both use the exact same prompt format.
torch/transformers are imported lazily so make_data.py and score.py run without them.
"""

from __future__ import annotations

import json
import os
import resource
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

# GB10 workaround 1: on these nodes (driver 595.58.03) a plain cudaMalloc block of >= 4 GiB gives
# "illegal memory access" when a kernel writes across it (see diag_alloc.py). transformers'
# allocator warmup makes exactly such a block. The VMM-backed expandable segments allocator is fine.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# Debug aid: `kill -USR1 <pid>` prints all Python stacks to stderr; QLORA_STACKDUMP_S=N dumps every N s.
import faulthandler, signal, sys  # noqa: E401,E402
faulthandler.register(signal.SIGUSR1, file=sys.stderr, all_threads=True)
if os.environ.get("QLORA_STACKDUMP_S"):
    faulthandler.dump_traceback_later(int(os.environ["QLORA_STACKDUMP_S"]), repeat=True, file=sys.stderr)


def patch_transformers_loading() -> None:
    """GB10 workaround 2: a host->device copy straight out of a safetensors mmap whose pages are not
    yet resident (the HF cache is on NFS) hangs inside libcuda with the GPU idle (diag_copy.py).
    Fault the pages in on the CPU first by cloning each tensor before `.to(cuda)`."""
    import torch
    import transformers.core_model_loading as cml

    if getattr(cml, "_qlora_patched", False):
        return

    def _materialize_copy(tensor, device=None, dtype=None):
        tensor = tensor[...]
        if device is not None and torch.device(device).type == "cuda":
            tensor = tensor.clone()
        if dtype is not None or device is not None:
            tensor = tensor.to(device=device, dtype=dtype)
        return tensor

    cml._materialize_copy = _materialize_copy
    cml._qlora_patched = True


def prefetch(path: str | Path) -> None:
    """Read a file once so its pages are resident before any library maps it and copies to GPU."""
    with open(path, "rb") as f:
        while f.read(64 << 20):
            pass


def drop_page_cache(model_id: str) -> None:
    """Ask the kernel to drop the (clean) page-cache pages of the model shards after loading, so the
    ~bf16-sized file cache does not sit in GB10's shared CPU/GPU memory pool."""
    try:
        from huggingface_hub import try_to_load_from_cache

        p = Path(model_id)
        snap = p if p.is_dir() else Path(try_to_load_from_cache(model_id, "config.json")).parent
        for f in snap.glob("*.safetensors"):
            fd = os.open(os.path.realpath(f), os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
    except Exception as e:  # best effort
        print(f"[common] drop_page_cache skipped: {e}", flush=True)

# The short system prompt used in BOTH training and evaluation (with and without the adapter),
# so the "before" numbers measure the base model given the same instructions.
SYSTEM_PROMPT = (
    "You are co_TA, a teaching assistant for ECE 20700 Lab 5 (RC filters). "
    "Guide students toward understanding the concepts, procedures, equipment, and errors "
    "without simply giving them the final answer."
)

# LoRA goes only on the language model's attention and MLP projections.
# Gemma 4: the vision tower uses Gemma4ClippableLinear (inner `.linear`), the audio tower (E2B only)
# too; this regex never matches them, nor per-layer-input gates, embeddings, or lm_head.
# Note: some layers lack k_proj/v_proj (E2B kv-shared layers; 31B full-attention layers have
# attention_k_eq_v so no v_proj); the regex simply matches whatever exists.
# Qwen3.5 (Swift-1.5): 3 of every 4 layers are Gated DeltaNet (`linear_attn`), the 4th full attention
# (`self_attn`). In linear_attn we target the three big projections: in_proj_qkv (q,k,v before the
# causal conv), in_proj_z (output gate) and out_proj. in_proj_a / in_proj_b (hidden -> 32 heads)
# are left alone: they set the per-head decay and write strength of the recurrence, are tiny
# (rank 16 would be half their output dim) and are the numerically touchy part. conv1d, A_log,
# dt_bias and norms are not nn.Linear. The vision tower (`model.visual`) and the MTP head
# (`mtp.*`, not even loaded by transformers) are never matched.
TARGET_MODULES_REGEX = (
    r"^model\.language_model\.layers\.\d+\."
    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
    r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)"
    r"|mlp\.(gate_proj|up_proj|down_proj))$"
)


def rss_gb() -> float:
    """Peak resident set size of this process in GB (Linux ru_maxrss is in KB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2


def current_rss_gb() -> float:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024**2
    except OSError:
        pass
    return float("nan")


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path: str | Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")


def bnb_config():
    import torch
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )


def load_4bit_model(model_id: str, attn_implementation: str = "sdpa"):
    """Load the base model quantized to 4-bit NF4 on GPU 0. Returns (model, tokenizer, stats)."""
    return load_model(model_id, "nf4", attn_implementation)


def load_model(model_id: str, base_mode: str = "nf4", attn_implementation: str = "sdpa"):
    """Load the base model on GPU 0, either quantized to 4-bit NF4 (QLoRA) or as plain bf16
    (base_mode="bf16", for LoRA on unquantized weights). Returns (model, tokenizer, stats)."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    assert base_mode in ("nf4", "bf16"), base_mode
    patch_transformers_loading()
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_id)
    kw = {"quantization_config": bnb_config()} if base_mode == "nf4" else {}
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation=attn_implementation,
        **kw,
    )
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    drop_page_cache(model_id)
    stats = {
        "load_time_s": round(load_s, 1),
        "after_load_cuda_allocated_gb": round(torch.cuda.memory_allocated() / 1024**3, 2),
        "after_load_cuda_reserved_gb": round(torch.cuda.memory_reserved() / 1024**3, 2),
        "load_peak_cuda_allocated_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
        "after_load_rss_gb": round(current_rss_gb(), 2),
        "load_peak_rss_gb": round(rss_gb(), 2),
        "model_memory_footprint_gb": round(model.get_memory_footprint() / 1024**3, 2),
    }
    return model, tok, stats


def prompt_messages(question: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]


def prompt_ids(tok, question: str) -> list[int]:
    """Token ids of system+user plus the generation prompt, exactly as at inference time
    (and as vLLM's chat endpoint renders it). Thinking stays off (template default)."""
    out = tok.apply_chat_template(
        prompt_messages(question), add_generation_prompt=True, tokenize=True, return_dict=True
    )
    return list(out["input_ids"])


def end_of_turn_id(tok) -> int:
    tid = tok.convert_tokens_to_ids("<turn|>")
    assert isinstance(tid, int) and tid != tok.unk_token_id, "could not find <turn|> token"
    return tid


def gpu_info() -> dict:
    import torch

    p = torch.cuda.get_device_properties(0)
    return {
        "gpu": p.name,
        "capability": f"sm_{p.major}{p.minor}",
        "total_memory_gb": round(p.total_memory / 1024**3, 1),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "hostname": os.uname().nodename,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }


def lib_versions() -> dict:
    import bitsandbytes
    import peft
    import torch
    import transformers

    import importlib.metadata as md
    import importlib.util

    def _ver(dist):
        try:
            return md.version(dist)
        except md.PackageNotFoundError:
            return None

    return {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "bitsandbytes": bitsandbytes.__version__,
        # Qwen3.5 Gated DeltaNet: transformers uses flash-linear-attention / causal-conv1d when
        # importable, else its (much slower) pure-torch reference path.
        "fla": _ver("flash-linear-attention") if importlib.util.find_spec("fla") else None,
        "causal_conv1d": _ver("causal-conv1d") if importlib.util.find_spec("causal_conv1d") else None,
    }
