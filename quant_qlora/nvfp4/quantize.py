#!/usr/bin/env python3
"""NVFP4 post-training quantization of a bf16 Qwen3.5-family checkpoint with NVIDIA ModelOpt, exported
in the HF format vLLM loads as `modelopt`. Runs in .venv-modelopt (see README.md), on a GB10 node.

    .venv-modelopt/bin/python quantize.py --src ukisai/Swift-1.5-Ornith-9B --key ornith9b-nvfp4-base \
        --calib /scratch/rowdy/gopal21/gb10_sweep/calib/ornith9b/calib.jsonl

Recipe (default; the same for base, QLoRA-merged and push checkpoints):
  * MLP gate/up/down: NVFP4 W4A4 (FP4 E2M1 weights and activations, 16-element blocks, FP8 E4M3 block
    scales + a per-tensor FP32 scale), so vLLM can run its CUTLASS FP4 GEMM (or Marlin, weight-only).
  * attention: FP8 W8A8 per-tensor for self_attn q/k/v/o and Gated-DeltaNet in_proj_qkv/in_proj_z/
    out_proj (--attn fp8). This is what both ukisai's 27B NVFP4 and NVIDIA's Qwen3.6-35B-A3B NVFP4
    builds do, and what ModelOpt's own qwen3_5 recipes do. --attn nvfp4 puts them in NVFP4 too.
  * bf16: lm_head (--quant-lm-head to make it NVFP4 like ukisai/NVIDIA), embeddings, the vision tower,
    the MTP layer, linear_attn in_proj_a/in_proj_b/conv1d, norms. KV cache is not quantized.
  * calibration: ModelOpt "max" on the --calib chats (make_calib.py), one chat per forward.
Then the MTP weights, which transformers drops on load (`_keys_to_ignore_on_load_unexpected =
["^mtp.*"]`), are copied bit-for-bit from the bf16 source into the export (extra_state_dict) and
listed in the quantization ignore list (`mtp*`). Output: <out-root>/<key>/ with sweep_meta.json.
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # GB10 workaround A

import argparse  # noqa: E402
import copy  # noqa: E402
import datetime as dt  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import resource  # noqa: E402
import shutil  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

OUT_ROOT = "/scratch/rowdy/gopal21/gb10_sweep/ckpts"
COPY_FILES = ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja",
              "special_tokens_map.json", "added_tokens.json", "preprocessor_config.json",
              "processor_config.json", "video_preprocessor_config.json", "generation_config.json",
              "LICENSE", "LICENSE-APACHE-2.0", "LICENSE-ORNITH", "NOTICE"]
FP8 = {"num_bits": (4, 3), "axis": None}
ATTN_PATTERNS = ["*self_attn*", "*linear_attn.in_proj_qkv*", "*linear_attn.in_proj_z*", "*linear_attn.out_proj*"]
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


class MemWatch:
    """Peak node memory (MemTotal - MemAvailable; GB10 CPU and GPU share one pool) and peak RSS."""

    def __init__(self, interval=1.0):
        self.peak_used = 0.0
        self.base_used = self._used()
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, args=(interval,), daemon=True)
        self._t.start()

    @staticmethod
    def _used() -> float:
        m = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                m[k] = int(v.split()[0]) * 1024
        return (m["MemTotal"] - m["MemAvailable"]) / 2**30

    def _run(self, interval):
        while not self._stop.is_set():
            self.peak_used = max(self.peak_used, self._used())
            time.sleep(interval)

    def snapshot(self) -> dict:
        import torch
        return {"node_used_gib": round(self._used(), 2), "node_used_peak_gib": round(self.peak_used, 2),
                "node_used_at_start_gib": round(self.base_used, 2),
                "rss_peak_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2),
                "cuda_alloc_peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}


def patch_transformers_loading() -> None:
    """GB10 workaround B for transformers: a host->device copy straight out of an NFS-backed
    safetensors mmap can hang in libcuda; clone on the CPU first (same fix as quant_qlora/qlora)."""
    import torch
    import transformers.core_model_loading as cml

    if not hasattr(cml, "_materialize_copy"):
        log("warning: transformers.core_model_loading._materialize_copy missing; loading unpatched")
        return

    def _materialize_copy(tensor, device=None, dtype=None):
        tensor = tensor[...]
        if device is not None and torch.device(device).type == "cuda":
            tensor = tensor.clone()
        if dtype is not None or device is not None:
            tensor = tensor.to(device=device, dtype=dtype)
        return tensor

    cml._materialize_copy = _materialize_copy


def drop_page_cache(src: Path) -> None:
    for f in src.glob("*.safetensors"):
        try:
            fd = os.open(os.path.realpath(f), os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
        except OSError:
            pass


def resolve_src(src: str) -> Path:
    if Path(src).is_dir():
        return Path(src).resolve()
    # snapshot_download(local_files_only=True) refuses snapshots with any file missing (e.g. a README
    # banner image we never downloaded), so resolve refs/main in the HF cache directly.
    from huggingface_hub.constants import HF_HUB_CACHE
    repo = Path(HF_HUB_CACHE) / ("models--" + src.replace("/", "--"))
    commit = (repo / "refs" / "main").read_text().strip()
    snap = repo / "snapshots" / commit
    if not (snap / "config.json").exists():
        raise SystemExit(f"{src}: no cached snapshot at {snap}")
    return snap


def build_quant_cfg(attn: str, quant_lm_head: bool) -> dict:
    import modelopt.torch.quantization as mtq

    cfg = copy.deepcopy(mtq.NVFP4_DEFAULT_CFG)  # W4A4 NVFP4 on every linear, minus default exclusions
    q = cfg["quant_cfg"]
    nvfp4 = next(e["cfg"] for e in q if e.get("quantizer_name") == "*weight_quantizer")
    if attn == "fp8":
        for p in ATTN_PATTERNS:
            q += [{"quantizer_name": p + "weight_quantizer", "cfg": dict(FP8)},
                  {"quantizer_name": p + "input_quantizer", "cfg": dict(FP8)}]
    elif attn == "bf16":
        q += [{"quantizer_name": p, "enable": False} for p in ATTN_PATTERNS]
    if quant_lm_head:
        q += [{"quantizer_name": "*lm_head*weight_quantizer", "cfg": copy.deepcopy(nvfp4)},
              {"quantizer_name": "*lm_head*input_quantizer", "cfg": copy.deepcopy(nvfp4)}]
    # Re-assert the bf16 parts last so no pattern above can re-enable them.
    keep = ["*visual*", "*vision*", "mtp*", "*mtp.*", "*embed_tokens*", "*linear_attn.in_proj_a*",
            "*linear_attn.in_proj_b*", "*linear_attn.conv1d*", "*mlp.gate.*", "*shared_expert_gate*"]
    if not quant_lm_head:
        keep.append("*lm_head*")
    q += [{"quantizer_name": p, "enable": False} for p in keep]
    return cfg


def load_calib(path: str, n: int) -> list[str]:
    rows = [json.loads(line) for line in open(path) if line.strip()]
    if n <= 0 or not rows:
        raise ValueError("calibration requires samples and a positive sample count")
    th = [r for r in rows if r.get("thinking")]
    no = [r for r in rows if not r.get("thinking")]
    # keep the thinking/non-thinking balance when subsetting
    k = min(len(th), (n + 1) // 2)
    sel = th[:k] + no[: n - k]
    if len(sel) < min(n, len(rows)):
        sel += th[k:k + n - len(sel)]
    return [r["text"] for r in sel]


def require_integrity(verification: dict) -> None:
    if not verification["mtp_bit_exact"]:
        raise ValueError("MTP tensors changed during export; checkpoint will not be published")
    if verification["n_missing_source_tensors"]:
        raise ValueError("export is missing source tensors; checkpoint will not be published")


def mtp_tensors(src: Path) -> dict:
    """All mtp.* tensors from the bf16 source shards, unchanged (bf16)."""
    from safetensors import safe_open

    idx = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    keys = sorted(k for k in idx if k.startswith("mtp."))
    out = {}
    for shard in sorted({idx[k] for k in keys}):
        with safe_open(str(src / shard), framework="pt", device="cpu") as f:
            for k in keys:
                if idx[k] == shard:
                    out[k] = f.get_tensor(k).clone()
    return out


def verify_and_fix(out: Path, src: Path, mtp: dict, args) -> dict:
    """Check the export against the source and make sure MTP is present and excluded."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    idx_path = out / "model.safetensors.index.json"
    if idx_path.exists():
        index = json.loads(idx_path.read_text())
    else:  # single-file export
        with safe_open(str(out / "model.safetensors"), framework="pt") as f:
            index = {"metadata": {}, "weight_map": {k: "model.safetensors" for k in f.keys()}}
    wm = index["weight_map"]
    missing_mtp = [k for k in mtp if k not in wm]
    if missing_mtp:  # exporter dropped them: write our own shard and index it
        log(f"MTP: {len(missing_mtp)} tensors missing from export, writing model-mtp.safetensors")
        save_file({k: mtp[k].contiguous() for k in missing_mtp}, str(out / "model-mtp.safetensors"),
                  metadata={"format": "pt"})
        for k in missing_mtp:
            wm[k] = "model-mtp.safetensors"
        idx_path.write_text(json.dumps(index, indent=2))
    # bit-exact check of the MTP tensors in the output
    mtp_ok = True
    for shard in sorted({wm[k] for k in mtp}):
        with safe_open(str(out / shard), framework="pt") as f:
            for k in mtp:
                if wm[k] == shard:
                    t = f.get_tensor(k)
                    if (t.dtype != mtp[k].dtype or t.shape != mtp[k].shape
                            or not torch.equal(t.reshape(-1).view(torch.uint8),
                                               mtp[k].reshape(-1).view(torch.uint8))):
                        mtp_ok = False
                        log(f"MTP mismatch: {k} {t.dtype}{tuple(t.shape)}")
    # every source tensor must still exist (quantized ones keep their .weight name)
    src_keys = set(json.loads((src / "model.safetensors.index.json").read_text())["weight_map"])
    missing = sorted(src_keys - set(wm))
    extra_kinds = sorted({k.rsplit(".", 1)[-1] for k in set(wm) - src_keys})

    # mtp* must be in the ignore lists of hf_quant_config.json and config.json
    hq_path = out / "hf_quant_config.json"
    hq = json.loads(hq_path.read_text())
    excl = hq["quantization"].setdefault("exclude_modules", [])
    if "mtp*" not in excl:
        excl.append("mtp*")
        hq_path.write_text(json.dumps(hq, indent=4))
    cfg_path = out / "config.json"
    cfg = json.loads(cfg_path.read_text())
    qc = cfg.get("quantization_config", {})
    ign = qc.setdefault("ignore", [])
    if "mtp*" not in ign:
        ign.append("mtp*")
    cfg["quantization_config"] = qc
    # the exporter writes config from the in-memory model; keep the source's MTP/text settings
    scfg = json.loads((src / "config.json").read_text())
    stc, otc = scfg.get("text_config", scfg), cfg.get("text_config", cfg)
    restored = []
    for k in ("mtp_num_hidden_layers", "mtp_use_dedicated_embeddings"):
        if k in stc and otc.get(k) != stc[k]:
            otc[k] = stc[k]
            restored.append(k)
    cfg_path.write_text(json.dumps(cfg, indent=2))

    # layer formats actually exported
    ql = hq["quantization"].get("quantized_layers") or {}
    fmt_counts: dict = {}
    for name, v in ql.items():
        key = (re.sub(r"\.\d+\.", ".N.", name), v.get("quant_algo"))
        fmt_counts[key] = fmt_counts.get(key, 0) + 1
    if not ql:  # single-format export
        fmt_counts[("*", hq["quantization"].get("quant_algo"))] = 1
    return {"mtp_tensors": len(mtp), "mtp_bit_exact": mtp_ok, "mtp_written_separately": bool(missing_mtp),
            "missing_source_tensors": missing[:50], "n_missing_source_tensors": len(missing),
            "new_tensor_kinds": extra_kinds, "config_restored": restored,
            "quant_algo": hq["quantization"].get("quant_algo"), "exclude_modules": excl,
            "layer_formats": {f"{k[0]} {k[1]}": c for k, c in sorted(fmt_counts.items())}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="bf16 HF dir or hub id (HF cache, offline)")
    ap.add_argument("--key", required=True, help="checkpoint key <model>-nvfp4-<train>[-suffix]")
    ap.add_argument("--calib", required=True, help="calib.jsonl from make_calib.py")
    ap.add_argument("--source-note", default="", help="free text for sweep_meta notes (e.g. adapter path)")
    ap.add_argument("--out-root", default=OUT_ROOT)
    ap.add_argument("--attn", choices=["fp8", "nvfp4", "bf16"], default="fp8")
    ap.add_argument("--quant-lm-head", action="store_true")
    ap.add_argument("--calib-n", type=int, default=512)
    ap.add_argument("--calib-max-len", type=int, default=4096)
    ap.add_argument("--max-shard-size", default="4GB", help="<=4 GiB keeps vLLM eager loading safe on GB10")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--save-ptq", help="save uncompressed ModelOpt PTQ training state to this scratch .pth")
    ap.add_argument("--restore-ptq", help="restore that exact PTQ state before QAD, instead of recalibrating")
    ap.add_argument("--qad-data", help="core training chats; distil the PTQ student from the bf16 --src")
    ap.add_argument("--qad-eval-file", help="held-out eval JSONL for training/eval overlap screening")
    ap.add_argument("--qad-epochs", type=int, default=1)
    ap.add_argument("--qad-max-steps", type=int, default=0)
    ap.add_argument("--qad-max-len", type=int, default=4096)
    ap.add_argument("--qad-lr", type=float, default=1e-5)
    args = ap.parse_args()
    if bool(args.qad_data) != bool(args.restore_ptq) or (args.qad_data and not args.qad_eval_file):
        ap.error("QAD requires --qad-data, --restore-ptq and --qad-eval-file together")
    if args.qad_data and (not args.key.startswith("ornith9b-nvfp4-") or args.key.split("-")[2] not in ("qad", "max")):
        ap.error("QAD is an Ornith-9B NVFP4 push checkpoint (train qad|max)")

    import torch
    import transformers
    import modelopt
    import modelopt.torch.quantization as mtq
    import modelopt.torch.opt as mto
    from modelopt.torch.export import export_hf_checkpoint

    parts = args.key.split("-")
    assert len(parts) >= 3 and parts[1] == "nvfp4", f"key must be <model>-nvfp4-<train>: {args.key}"
    out = Path(args.out_root) / args.key
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} exists (use --overwrite)")
    tmp = Path(str(out) + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)

    src = resolve_src(args.src)
    log(f"src {src}\nout {out}\nmodelopt {modelopt.__version__} transformers {transformers.__version__} "
        f"torch {torch.__version__}")
    mem = MemWatch()
    stats: dict = {"t": {}}

    # 1. load bf16 on the GPU
    patch_transformers_loading()
    t = time.time()
    hf_cfg = transformers.AutoConfig.from_pretrained(src)
    cls = getattr(transformers, hf_cfg.architectures[0])
    model = cls.from_pretrained(src, dtype=torch.bfloat16, device_map={"": 0})
    model.eval()
    tok = transformers.AutoTokenizer.from_pretrained(src)
    torch.cuda.synchronize()
    drop_page_cache(src)
    stats["t"]["load_s"] = round(time.time() - t, 1)
    stats["mem_after_load"] = mem.snapshot()
    log(f"loaded {cls.__name__} in {stats['t']['load_s']} s; mem {stats['mem_after_load']}")

    # 2. calibrate + quantize (fake-quant in place)
    texts = load_calib(args.calib, args.calib_n)
    cfg = build_quant_cfg(args.attn, args.quant_lm_head)
    logits_kw = {} if args.quant_lm_head else {"logits_to_keep": 1}
    ntok = 0

    def forward_loop(m):
        nonlocal ntok
        t1 = time.time()
        for i, text in enumerate(texts):
            ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[:, : args.calib_max_len]
            ntok += ids.shape[1]
            with torch.no_grad():
                m(input_ids=ids.to(m.device), use_cache=False, **logits_kw)
            if (i + 1) % 64 == 0 or i + 1 == len(texts):
                log(f"calib {i + 1}/{len(texts)} samples, {ntok} tokens, {ntok / (time.time() - t1):.0f} tok/s")

    t = time.time()
    if args.restore_ptq:
        ptq_meta = json.loads(Path(args.restore_ptq + ".json").read_text())
        if (ptq_meta.get("source") != str(src)
                or ptq_meta.get("quant_cfg") != json.loads(json.dumps(cfg))):
            raise ValueError("PTQ state source/recipe differs from --src or quantization settings")
        model = mto.restore(model, args.restore_ptq)
    else:
        model = mtq.quantize(model, cfg, forward_loop)
    torch.cuda.synchronize()
    stats["t"]["calib_s"] = round(time.time() - t, 1)
    stats["calib_tokens"] = ntok
    stats["mem_after_calib"] = mem.snapshot()
    log(f"quantized in {stats['t']['calib_s']} s; mem {stats['mem_after_calib']}")
    if args.save_ptq:
        state = Path(args.save_ptq)
        state.parent.mkdir(parents=True, exist_ok=True)
        mto.save(model, str(state))
        Path(str(state) + ".json").write_text(json.dumps({"source": str(src), "quant_cfg": cfg}))
    if args.qad_data:
        # Data is checked before training; teacher stays frozen, including bf16 exclusions.
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from quant_qlora.qlora.traces import check_disjoint, read_jsonl, semantic_encoder
        from quant_qlora.nvfp4.qad import load_sequences, train_quantized_student
        training = read_jsonl(args.qad_data)
        check_disjoint(training, read_jsonl(args.qad_eval_file),
                       semantic_encoder=semantic_encoder("sentence-transformers/all-MiniLM-L6-v2"))
        sequences = load_sequences(args.qad_data, tok, args.qad_max_len)
        teacher = cls.from_pretrained(src, dtype=torch.bfloat16, device_map={"": 0})
        teacher.config.use_cache = False
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        stats["qad"] = train_quantized_student(model, teacher, sequences, epochs=args.qad_epochs,
                                               lr=args.qad_lr, max_steps=args.qad_max_steps)
        del teacher
        torch.cuda.empty_cache()

    # quantizer summary (enabled formats per module family), kept in the output dir
    summ: dict = {}
    for name, mod in model.named_modules():
        wq = getattr(mod, "weight_quantizer", None)
        if wq is None:
            continue
        fam = re.sub(r"\.\d+\.", ".N.", name)
        fmt = "bf16"
        if getattr(wq, "is_enabled", False):
            nb = getattr(wq, "num_bits", None)
            fmt = {(2, 1): "nvfp4", (4, 3): "fp8"}.get(tuple(nb) if isinstance(nb, (tuple, list)) else nb, str(nb))
            iq = getattr(mod, "input_quantizer", None)
            fmt += "-w-only" if not (iq is not None and iq.is_enabled) else ""
        summ.setdefault(f"{fam} {fmt}", 0)
        summ[f"{fam} {fmt}"] += 1
    stats["quantizer_summary"] = summ

    # 3. export with the MTP tensors put back
    mtp = mtp_tensors(src)
    model._mtp_layer_prefixes = ["mtp"]  # -> 'mtp*' in exclude_modules / ignore
    t = time.time()
    with torch.inference_mode():
        export_hf_checkpoint(model, export_dir=tmp, extra_state_dict=mtp, max_shard_size=args.max_shard_size)
    stats["t"]["export_s"] = round(time.time() - t, 1)
    stats["mem_after_export"] = mem.snapshot()
    log(f"exported in {stats['t']['export_s']} s; mem {stats['mem_after_export']}")
    del model
    torch.cuda.empty_cache()

    for name in COPY_FILES:
        if (src / name).exists() and not (tmp / name).exists():
            shutil.copy2(src / name, tmp / name)
    stats["verify"] = verify_and_fix(tmp, src, mtp, args)
    log("verify:", json.dumps(stats["verify"], indent=1))
    require_integrity(stats["verify"])

    size = sum(os.path.getsize(f) for f in glob.glob(str(tmp / "*.safetensors")))
    calib_meta_p = Path(args.calib).with_name("calib_meta.json")
    calib_meta = json.loads(calib_meta_p.read_text()) if calib_meta_p.exists() else {}
    model_name, fmt, train = parts[0], parts[1], parts[2]
    attn_txt = {"fp8": "FP8 W8A8 attention (self_attn + linear_attn qkv/z/out)",
                "nvfp4": "NVFP4 attention", "bf16": "bf16 attention"}[args.attn]
    recipe = (f"modelopt {modelopt.__version__} PTQ max-calib: NVFP4 W4A4 MLP, {attn_txt}, "
              f"{'NVFP4' if args.quant_lm_head else 'bf16'} lm_head; bf16 embeddings, vision tower, "
              f"MTP, linear_attn in_proj_a/b+conv1d; KV cache unquantized")
    meta = {
        "key": args.key, "model": model_name, "fmt": fmt, "train": train,
        "source": args.src if not Path(args.src).is_dir() else str(src),
        "recipe": recipe,
        "qad": stats.get("qad"),
        "mtp_layers": int(getattr(getattr(hf_cfg, "text_config", hf_cfg), "mtp_num_hidden_layers", 0) or 0),
        "created": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "notes": (f"{args.source_note + '; ' if args.source_note else ''}"
                  f"calib {args.calib} ({len(texts)} chats, {stats['calib_tokens']} tokens, "
                  f"{calib_meta.get('n_thinking', '?')} with thinking, max_len {args.calib_max_len}, "
                  f"traces by {calib_meta.get('model', '?')}); "
                  f"MTP copied bit-exact from source: {stats['verify']['mtp_bit_exact']}; "
                  f"weights {size / 2**30:.1f} GiB; peak node mem {mem.peak_used:.1f} GiB; "
                  f"src snapshot {src}"),
    }
    (tmp / "sweep_meta.json").write_text(json.dumps(meta, indent=1))
    stats.update({"args": vars(args), "src": str(src), "weights_gib": round(size / 2**30, 2),
                  "versions": {"modelopt": modelopt.__version__, "transformers": transformers.__version__,
                               "torch": torch.__version__},
                  "quant_cfg": json.loads(json.dumps(cfg, default=str)), "mem_final": mem.snapshot(),
                  "total_s": round(time.time() - T0, 1)})
    (tmp / "quantize_log.json").write_text(json.dumps(stats, indent=1, default=str))
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
    # flush the new shards and drop them (and the source) from the page cache: GB10 counts cached pages
    # as used memory, which would fail vLLM's startup memory check right after this
    for f in list(out.glob("*.safetensors")):
        fd = os.open(f, os.O_RDONLY)
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
    drop_page_cache(src)
    log(f"done: {out} ({size / 2**30:.1f} GiB), peak node mem {mem.peak_used:.1f} GiB")


if __name__ == "__main__":
    main()
