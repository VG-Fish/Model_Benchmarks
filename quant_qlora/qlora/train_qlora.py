"""QLoRA / LoRA trainer: LoRA on the language model's attention, linear-attention and MLP projections
of a 4-bit NF4 base (QLoRA, default) or of the plain bf16 base (--base-mode bf16), trained on chat
`messages` JSONL with the loss on assistant tokens only (thinking block included, rendered by the
model's own chat template; see chat_data.py and README.md).

    ./ctr python quant_qlora/qlora/train_qlora.py --model ukisai/Swift-1.5-Ornith-9B \
        --train data/train_swift.jsonl --out /scratch/rowdy/gopal21/gb10_sweep/adapters/ornith9b-qlora

    # 9B-lora64: LoRA on the bf16 weights at rank 64
    ... --base-mode bf16 --rank 64 --alpha 128

Defaults follow the Gemma 4 31B run: r 16, alpha 32, lr 1e-4, 2 epochs, 8 examples per optimizer
step. Each step's examples are packed into micro-batches of at most --micro-tokens padded tokens
(gradient accumulation), so long thinking traces and short thinking-off turns share a step without
blowing up memory. The LM-head loss is computed only at supervised positions, in chunks, so the
248k-entry vocabulary never materialises logits for a whole batch.

Writes <out>/adapter/ (adapter_model.safetensors + adapter_config.json), <out>/train_log.jsonl
(per-step loss curve) and <out>/train_metrics.json (time, tokens/s, peak memory, sizes).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import threading
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
import torch.utils.checkpoint

try:
    from .chat_data import load_examples
    from .common import (
        TARGET_MODULES_REGEX, current_rss_gb, gpu_info, lib_versions, load_model, read_jsonl, rss_gb,
        write_json,
    )
except ImportError:  # direct script invocation, retained for existing sbatch jobs
    from chat_data import load_examples
    from common import (
        TARGET_MODULES_REGEX, current_rss_gb, gpu_info, lib_versions, load_model, read_jsonl, rss_gb,
        write_json,
    )


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ukisai/Swift-1.5-Ornith-9B", help="HF id or local dir of the bf16 base")
    ap.add_argument("--train", required=True, help="chat messages JSONL (README.md)")
    ap.add_argument("--heldout", default=None, help="optional JSONL, same format: loss reported, never trained on")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-mode", choices=["nf4", "bf16"], default="nf4",
                    help="nf4: QLoRA on a bitsandbytes NF4 copy; bf16: LoRA on the unquantized weights")
    ap.add_argument("--rank", "--r", dest="rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--target-modules", default=TARGET_MODULES_REGEX, help="PEFT target_modules regex")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=8, help="examples per optimizer step (effective batch)")
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--micro-tokens", type=int, default=0,
                    help="max padded tokens per forward pass (default: --max-seq-len)")
    ap.add_argument("--overlong", choices=["drop", "truncate"], default="drop",
                    help="examples longer than --max-seq-len: drop them (default) or cut them")
    ap.add_argument("--train-on", choices=["all", "last"], default="all", help="which assistant turns get loss")
    ap.add_argument("--lm-chunk", type=int, default=2048, help="positions per chunk of the LM-head loss")
    ap.add_argument("--optim", choices=["paged_adamw_8bit", "adamw"], default="paged_adamw_8bit")
    ap.add_argument("--prep", choices=["lean", "peft"], default="lean",
                    help="lean: freeze base, keep non-quantized weights bf16, grad checkpointing; "
                         "peft: peft.prepare_model_for_kbit_training (upcasts non-4bit weights to fp32) + bf16 autocast")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=0, help="debug: stop after N optimizer steps")
    args = ap.parse_args()
    args.micro_tokens = args.micro_tokens or args.max_seq_len
    assert args.micro_tokens >= args.max_seq_len, "--micro-tokens must be >= --max-seq-len"
    return args


class MemSampler(threading.Thread):
    """Samples process RSS, system MemAvailable every 0.5 s."""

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


def micro_batches(exs: list[dict], budget: int) -> list[list[dict]]:
    """Pack one step's examples, longest first, into micro-batches of <= budget padded tokens."""
    out, cur, cur_max = [], [], 0
    for e in sorted(exs, key=lambda e: -e["n_tokens"]):
        m = max(cur_max, e["n_tokens"])
        if cur and m * (len(cur) + 1) > budget:
            out.append(cur)
            cur, m = [], e["n_tokens"]
        cur.append(e)
        cur_max = m
    if cur:
        out.append(cur)
    return out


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


class LossFn:
    """Summed next-token cross-entropy over supervised positions only: run the backbone, gather
    the hidden states whose next token is supervised, and push them through the LM head in
    checkpointed chunks (logits for a chunk are recomputed in backward instead of kept)."""

    def __init__(self, peft_model, chunk: int, autocast):
        inner = peft_model.get_base_model()
        self.backbone = inner.model
        self.head = inner.get_output_embeddings()
        cfg = inner.config
        self.softcap = getattr(cfg, "final_logit_softcapping", None) or \
            getattr(cfg.get_text_config(), "final_logit_softcapping", None)
        self.chunk = chunk
        self.autocast = autocast

    def _ce(self, h, t):
        logits = self.head(h).float()
        if self.softcap:
            logits = torch.tanh(logits / self.softcap) * self.softcap
        return F.cross_entropy(logits, t, reduction="sum")

    def __call__(self, ids, att, lab):
        with self.autocast():
            h = self.backbone(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
            tgt = lab[:, 1:]
            mask = tgt != -100
            hs, ts = h[:, :-1][mask], tgt[mask]
            total = h.new_zeros((), dtype=torch.float32)
            for s in range(0, ts.numel(), self.chunk):
                total = total + torch.utils.checkpoint.checkpoint(
                    self._ce, hs[s:s + self.chunk], ts[s:s + self.chunk], use_reentrant=False)
        return total, int(ts.numel())


@torch.no_grad()
def eval_loss(loss_fn, model, examples, pad_id, budget) -> float:
    model.eval()
    tot, n = 0.0, 0
    for mb in micro_batches(examples, budget):
        s, k = loss_fn(*collate(mb, pad_id, "cuda"))
        tot += s.item()
        n += k
    model.train()
    return tot / max(1, n)


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    sampler = MemSampler()
    sampler.start()

    print(f"[train] loading {args.model} base_mode={args.base_mode} ...", flush=True)
    model, tok, load_stats = load_model(args.model, args.base_mode)
    print(f"[train] load stats: {load_stats}", flush=True)
    print(f"[train] libs: {lib_versions()}", flush=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    train, data_stats = load_examples(tok, read_jsonl(args.train), args.max_seq_len, args.overlong, args.train_on)
    held, held_stats = ([], None)
    if args.heldout:
        held, held_stats = load_examples(tok, read_jsonl(args.heldout), args.max_seq_len, args.overlong, args.train_on)
    print(f"[train] data: {data_stats}", flush=True)
    assert train, "no training examples left"

    # ---- prepare for k-bit training + LoRA
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    gc_kwargs = {"use_reentrant": False}
    if args.prep == "peft" and args.base_mode == "nf4":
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

    lcfg = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout, bias="none",
                      target_modules=args.target_modules, task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    lora_modules = [n for n, m in model.named_modules() if hasattr(m, "lora_A") and len(m.lora_A) > 0]
    bad = [n for n in lora_modules if any(s in n for s in ("vision_tower", "audio_tower", ".visual.", "mtp."))]
    assert lora_modules and not bad, bad[:5]
    suffix_counts = dict(Counter(".".join(n.split(".")[-2:]) for n in lora_modules))
    lora_dtypes = sorted({str(p.dtype) for n, p in model.named_parameters() if p.requires_grad})
    print(f"[train] LoRA on {len(lora_modules)} modules {suffix_counts}; trainable {trainable/1e6:.2f} M "
          f"of {total/1e9:.2f} B ({100*trainable/total:.3f}%), dtypes {lora_dtypes}", flush=True)

    loss_fn = LossFn(model, args.lm_chunk, autocast)
    params = [p for p in model.parameters() if p.requires_grad]
    if args.optim == "paged_adamw_8bit":
        import bitsandbytes as bnb
        opt = bnb.optim.PagedAdamW8bit(params, lr=args.lr, weight_decay=0.0)
    else:
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    steps_per_epoch = math.ceil(len(train) / args.batch_size)
    total_steps = math.ceil(steps_per_epoch * args.epochs)
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    warmup = max(1, int(args.warmup_ratio * total_steps))

    def lr_at(step):  # linear warmup, cosine decay to 10%
        if step < warmup:
            return args.lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))

    heldout_loss = {}
    if held:
        heldout_loss["before"] = round(eval_loss(loss_fn, model, held, pad_id, args.micro_tokens), 4)
        print(f"[train] held-out loss before training: {heldout_loss['before']}", flush=True)

    # ---- train
    model.train()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    rss_before_train = current_rss_gb()
    log_f = open(out / "train_log.jsonl", "w")
    step, seen_tokens, sup_tokens, padded_tokens = 0, 0, 0, 0
    t_start = time.perf_counter()
    order: list[int] = []
    epoch_float, next_epoch_eval = 0.0, 1
    while step < total_steps:
        idx = []
        while len(idx) < args.batch_size:
            if not order:
                order = list(range(len(train)))
                random.shuffle(order)
            take = min(args.batch_size - len(idx), len(order))
            idx, order = idx + order[:take], order[take:]
        exs = [train[i] for i in idx]
        n_sup_step = sum(e["n_supervised"] for e in exs)
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        mbs = micro_batches(exs, args.micro_tokens)
        for mb in mbs:
            ids, att, lab = collate(mb, pad_id, "cuda")
            s, _ = loss_fn(ids, att, lab)
            (s / n_sup_step).backward()
            step_loss += s.item() / n_sup_step
            seen_tokens += int(att.sum())
            padded_tokens += ids.numel()
        sup_tokens += n_sup_step
        epoch_float += len(exs) / len(train)
        gnorm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        opt.step()
        step += 1
        el = time.perf_counter() - t_start
        rec = {"step": step, "epoch": round(epoch_float, 3), "loss": round(step_loss, 4),
               "grad_norm": round(gnorm, 4), "lr": lr_at(step - 1), "micro_batches": len(mbs),
               "step_tokens": sum(e["n_tokens"] for e in exs), "elapsed_s": round(el, 1),
               "tokens_per_s": round(seen_tokens / el, 1),
               "cuda_alloc_gb": round(torch.cuda.memory_allocated() / 1024**3, 2),
               "cuda_peak_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2)}
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        if step % args.log_every == 0 or step == total_steps:
            print(f"[train] {json.dumps(rec)}", flush=True)
        if held and (epoch_float + 1e-6 >= next_epoch_eval or step == total_steps):
            next_epoch_eval = int(epoch_float + 1e-6) + 1
            t_ev = time.perf_counter()
            key = f"epoch_{epoch_float:.2f}"
            heldout_loss[key] = round(eval_loss(loss_fn, model, held, pad_id, args.micro_tokens), 4)
            t_start += time.perf_counter() - t_ev  # exclude eval time from training time
            print(f"[train] held-out loss {key}: {heldout_loss[key]}", flush=True)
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
        "heldout_data": held_stats,
        "lora": {
            "base_mode": args.base_mode, "r": args.rank, "alpha": args.alpha, "dropout": args.dropout,
            "target_modules_regex": args.target_modules,
            "n_lora_modules": len(lora_modules), "modules_by_suffix": suffix_counts,
            "trainable_params": trainable, "total_params_incl_4bit_packed": total,
            "trainable_dtypes": lora_dtypes,
        },
        "train": {
            "optimizer_steps": step, "epochs": round(epoch_float, 3),
            "train_time_s": round(train_time, 1),
            "tokens_seen": seen_tokens, "supervised_tokens_seen": sup_tokens,
            "padded_tokens": padded_tokens,
            "tokens_per_s": round(seen_tokens / train_time, 1),
            "supervised_tokens_per_s": round(sup_tokens / train_time, 1),
            "loss_first_step": losses[0], "loss_last_step": losses[-1],
            "loss_mean_last_5": round(sum(losses[-5:]) / len(losses[-5:]), 4),
            "heldout_loss": heldout_loss,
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
