"""Short QLoRA loop: 4-bit NF4 base + LoRA on the language model's attention/MLP projections,
trained on the synthetic co_TA tutor data with the loss masked to assistant tokens only.

    ./ctr python quant_qlora/qlora/train_qlora.py --model google/gemma-4-E2B-it --out outputs/e2b

Writes <out>/adapter/ (adapter_model.safetensors + adapter_config.json), <out>/train_log.jsonl
(per-step loss curve) and <out>/train_metrics.json (time, tokens/s, peak memory, sizes).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import threading
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import torch

from common import (
    HERE, TARGET_MODULES_REGEX, current_rss_gb, end_of_turn_id, gpu_info, lib_versions,
    load_4bit_model, prompt_ids, read_jsonl, rss_gb, write_json,
)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-4-E2B-it")
    ap.add_argument("--train", default=str(HERE / "data/train.jsonl"))
    ap.add_argument("--heldout", default=str(HERE / "data/heldout.jsonl"),
                    help="reference replies; only used to report held-out loss, never trained on")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=8, help="micro-batch size")
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--max-seq-len", type=int, default=512)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--optim", choices=["paged_adamw_8bit", "adamw"], default="paged_adamw_8bit")
    ap.add_argument("--prep", choices=["lean", "peft"], default="lean",
                    help="lean: freeze base, keep non-quantized weights bf16, grad checkpointing; "
                         "peft: peft.prepare_model_for_kbit_training (upcasts non-4bit weights to fp32) + bf16 autocast")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=0, help="debug: stop after N optimizer steps")
    return ap.parse_args()


class MemSampler(threading.Thread):
    """Samples process RSS, system MemAvailable and CUDA allocated memory every 0.5 s."""

    def __init__(self):
        super().__init__(daemon=True)
        self.stop = threading.Event()
        self.max_rss = 0.0
        self.min_avail = float("inf")
        self.avail_start = self._avail()

    @staticmethod
    def _avail() -> float:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024**2
        return float("nan")

    def run(self):
        while not self.stop.is_set():
            self.max_rss = max(self.max_rss, current_rss_gb())
            self.min_avail = min(self.min_avail, self._avail())
            self.stop.wait(0.5)


def build_example(tok, rec: dict, eot: int, max_len: int):
    msgs = rec["messages"]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
    p = prompt_ids(tok, msgs[1]["content"])
    c = tok(msgs[2]["content"] + "<turn|>", add_special_tokens=False)["input_ids"]
    assert c[-1] == eot, "assistant completion must end with the <turn|> token"
    ids = p + c
    labels = [-100] * len(p) + c
    truncated = len(ids) > max_len
    return {"input_ids": ids[:max_len], "labels": labels[:max_len], "truncated": truncated,
            "n_prompt": len(p), "n_completion": len(c)}


def collate(batch, pad_id: int, device):
    L = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), L), -100, dtype=torch.long)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        ids[i, :n] = torch.tensor(b["input_ids"])
        lab[i, :n] = torch.tensor(b["labels"])
        att[i, :n] = 1
    return ids.to(device), att.to(device), lab.to(device)


def masked_loss(model, ids, att, lab, autocast):
    with autocast():
        out = model(input_ids=ids, attention_mask=att, labels=lab, use_cache=False)
    return out.loss


@torch.no_grad()
def eval_loss(model, examples, pad_id, bs, autocast) -> float:
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(examples), bs):
        batch = examples[i:i + bs]
        ids, att, lab = collate(batch, pad_id, "cuda")
        ntok = int((lab[:, 1:] != -100).sum())
        tot += masked_loss(model, ids, att, lab, autocast).item() * ntok
        n += ntok
    model.train()
    return tot / n


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    sampler = MemSampler()
    sampler.start()

    print(f"[train] loading {args.model} in 4-bit NF4 ...", flush=True)
    model, tok, load_stats = load_4bit_model(args.model)
    print(f"[train] load stats: {load_stats}", flush=True)
    eot = end_of_turn_id(tok)
    pad_id = tok.pad_token_id

    train = [build_example(tok, r, eot, args.max_seq_len) for r in read_jsonl(args.train)]
    held = [build_example(tok, r, eot, args.max_seq_len) for r in read_jsonl(args.heldout)]
    lens = [len(e["input_ids"]) for e in train]
    data_stats = {
        "n_train": len(train), "n_heldout_ref": len(held),
        "train_tokens_per_epoch": sum(lens),
        "train_supervised_tokens_per_epoch": sum(e["n_completion"] for e in train),
        "seq_len_mean": round(sum(lens) / len(lens), 1), "seq_len_max": max(lens),
        "n_truncated": sum(e["truncated"] for e in train),
    }
    print(f"[train] data: {data_stats}", flush=True)

    # ---- prepare for k-bit training + LoRA
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    gc_kwargs = {"use_reentrant": False}
    if args.prep == "peft":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                                gradient_checkpointing_kwargs=gc_kwargs)
        autocast = lambda: torch.autocast("cuda", dtype=torch.bfloat16)  # noqa: E731
    else:
        for p in model.parameters():
            p.requires_grad_(False)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gc_kwargs)
        model.enable_input_require_grads()
        autocast = nullcontext
    model.config.use_cache = False

    lcfg = LoraConfig(r=args.r, lora_alpha=args.alpha, lora_dropout=args.dropout, bias="none",
                      target_modules=TARGET_MODULES_REGEX, task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    lora_modules = [n for n, m in model.named_modules() if hasattr(m, "lora_A") and len(m.lora_A) > 0]
    assert lora_modules and not any("vision_tower" in n or "audio_tower" in n for n in lora_modules)
    suffix_counts = dict(Counter(n.split(".")[-1] for n in lora_modules))
    lora_dtypes = sorted({str(p.dtype) for n, p in model.named_parameters() if p.requires_grad})
    print(f"[train] LoRA on {len(lora_modules)} modules {suffix_counts}; trainable {trainable/1e6:.2f} M "
          f"of {total/1e9:.2f} B ({100*trainable/total:.3f}%), dtypes {lora_dtypes}", flush=True)

    params = [p for p in model.parameters() if p.requires_grad]
    if args.optim == "paged_adamw_8bit":
        import bitsandbytes as bnb
        opt = bnb.optim.PagedAdamW8bit(params, lr=args.lr, weight_decay=0.0)
    else:
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    steps_per_epoch = math.ceil(len(train) / (args.batch_size * args.grad_accum))
    total_steps = math.ceil(steps_per_epoch * args.epochs)
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    warmup = max(1, int(args.warmup_ratio * total_steps))

    def lr_at(step):  # linear warmup, cosine decay to 10%
        if step < warmup:
            return args.lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))

    heldout_loss = {"before": round(eval_loss(model, held, pad_id, args.batch_size, autocast), 4)}
    print(f"[train] held-out reference loss before training: {heldout_loss['before']}", flush=True)

    # ---- train
    model.train()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    rss_before_train = current_rss_gb()
    log_f = open(out / "train_log.jsonl", "w")
    step, seen_tokens, sup_tokens = 0, 0, 0
    t_start = time.perf_counter()
    order: list[int] = []
    epoch_float = 0.0
    while step < total_steps:
        if not order:
            order = list(range(len(train)))
            random.shuffle(order)
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            if not order:
                order = list(range(len(train)))
                random.shuffle(order)
            idx, order = order[:args.batch_size], order[args.batch_size:]
            ids, att, lab = collate([train[i] for i in idx], pad_id, "cuda")
            loss = masked_loss(model, ids, att, lab, autocast) / args.grad_accum
            loss.backward()
            step_loss += loss.item()
            seen_tokens += int(att.sum())
            sup_tokens += int((lab != -100).sum())
            epoch_float += len(idx) / len(train)
        gnorm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        opt.step()
        step += 1
        el = time.perf_counter() - t_start
        rec = {"step": step, "epoch": round(epoch_float, 3), "loss": round(step_loss, 4),
               "grad_norm": round(gnorm, 4), "lr": lr_at(step - 1), "elapsed_s": round(el, 1),
               "tokens_per_s": round(seen_tokens / el, 1),
               "cuda_alloc_gb": round(torch.cuda.memory_allocated() / 1024**3, 2)}
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        if step % args.log_every == 0 or step == total_steps:
            print(f"[train] {json.dumps(rec)}", flush=True)
        # held-out reference loss at each epoch boundary
        if int(epoch_float + 1e-6) > len(heldout_loss) - 1 or step == total_steps:
            key = f"epoch_{epoch_float:.2f}"
            if key not in heldout_loss:
                t_ev = time.perf_counter()
                heldout_loss[key] = round(eval_loss(model, held, pad_id, args.batch_size, autocast), 4)
                t_start += time.perf_counter() - t_ev  # exclude eval time from training time
                print(f"[train] held-out reference loss {key}: {heldout_loss[key]}", flush=True)
    torch.cuda.synchronize()
    train_time = time.perf_counter() - t_start
    log_f.close()
    peak_alloc = torch.cuda.max_memory_allocated() / 1024**3
    peak_reserved = torch.cuda.max_memory_reserved() / 1024**3

    # ---- save adapter
    adir = out / "adapter"
    t0 = time.perf_counter()
    model.save_pretrained(adir)
    save_s = time.perf_counter() - t0
    adapter_bytes = sum(f.stat().st_size for f in adir.rglob("*") if f.is_file())
    weights_bytes = sum(f.stat().st_size for f in adir.glob("adapter_model*"))
    sampler.stop.set()
    sampler.join()

    losses = [json.loads(l)["loss"] for l in open(out / "train_log.jsonl")]
    metrics = {
        "model_id": args.model,
        "args": vars(args),
        "env": {**gpu_info(), **lib_versions()},
        "load": load_stats,
        "data": data_stats,
        "lora": {
            "r": args.r, "alpha": args.alpha, "dropout": args.dropout,
            "target_modules_regex": TARGET_MODULES_REGEX,
            "n_lora_modules": len(lora_modules), "modules_by_suffix": suffix_counts,
            "trainable_params": trainable, "total_params_incl_4bit_packed": total,
            "trainable_dtypes": lora_dtypes,
        },
        "train": {
            "optimizer_steps": step, "epochs": round(epoch_float, 3),
            "train_time_s": round(train_time, 1),
            "tokens_seen": seen_tokens, "supervised_tokens_seen": sup_tokens,
            "tokens_per_s": round(seen_tokens / train_time, 1),
            "supervised_tokens_per_s": round(sup_tokens / train_time, 1),
            "loss_first_step": losses[0], "loss_last_step": losses[-1],
            "loss_mean_last_5": round(sum(losses[-5:]) / len(losses[-5:]), 4),
            "heldout_reference_loss": heldout_loss,
        },
        "memory": {
            "train_peak_cuda_allocated_gb": round(peak_alloc, 2),
            "train_peak_cuda_reserved_gb": round(peak_reserved, 2),
            "rss_before_train_gb": round(rss_before_train, 2),
            "process_peak_rss_gb_lifetime": round(rss_gb(), 2),
            "sampled_peak_rss_gb": round(sampler.max_rss, 2),
            "system_memavailable_start_gb": round(sampler.avail_start, 2),
            "system_memavailable_min_gb": round(sampler.min_avail, 2),
            "system_mem_used_delta_peak_gb": round(sampler.avail_start - sampler.min_avail, 2),
            "note": "GB10 has 128 GB unified CPU+GPU memory; cuda numbers are PyTorch allocator stats "
                    "(reset just before the training loop); RSS/MemAvailable cover the whole process "
                    "including loading and quantization.",
        },
        "adapter": {
            "path": str(adir.resolve()), "save_time_s": round(save_s, 2),
            "dir_bytes": adapter_bytes, "weights_bytes": weights_bytes,
            "weights_mb": round(weights_bytes / 1024**2, 1),
        },
    }
    write_json(out / "train_metrics.json", metrics)
    print(f"[train] done: {json.dumps(metrics['train'])}", flush=True)
    print(f"[train] memory: {json.dumps(metrics['memory'])}", flush=True)
    print(f"[train] adapter saved to {adir} ({weights_bytes/1024**2:.1f} MB weights)", flush=True)


if __name__ == "__main__":
    main()
