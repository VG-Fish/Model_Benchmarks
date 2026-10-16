"""DPO LoRA on a merged bf16 Swift checkpoint; one frozen base doubles as the reference.

All GPU imports are delayed until training. --preflight-data-only validates provenance,
grading and eval separation without a tokenizer; --preflight also checks template masking
and sequence lengths on CPU. Training never truncates a completion.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
import json
import math
from pathlib import Path
import random
import time

try:
    from .chat_data import build_example
    from .preference import preference_margin, validate_pairs
    from .traces import (LEVELS, add_data_args, data_inputs, data_manifest, make_judge, read_jsonl)
except ImportError:
    from chat_data import build_example
    from preference import preference_margin, validate_pairs
    from traces import (LEVELS, add_data_args, data_inputs, data_manifest, make_judge, read_jsonl)


def prepare_pairs(tokenizer, pairs, max_len=8192, seed=0):
    """Render each side with the model template; mask all except its assistant completion."""
    if max_len < 2:
        raise ValueError("max_len must be at least 2")
    prepared = []
    n_overlong = 0
    for pair in pairs:
        row = {"id": pair["id"], "level": pair["level"]}
        for side in ("chosen", "rejected"):
            rec = {"id": pair["id"], "level": pair["level"],
                   "messages": pair["prompt"] + [pair[side]],
                   "chat_template_kwargs": pair["chat_template_kwargs"]}
            row[side] = build_example(tokenizer, rec, max_len, train_on="last")
        if any(row[side]["too_long"] or not row[side]["n_supervised"] for side in ("chosen", "rejected")):
            n_overlong += 1
        else:
            prepared.append(row)
    levels = {level: [row for row in prepared if row["level"] == level] for level in LEVELS}
    n = min(map(len, levels.values()))
    if not n:
        raise ValueError("sequence limit leaves no complete DPO pairs at one or more reasoning levels")
    rng = random.Random(seed)
    kept = []
    for rows in levels.values():
        rng.shuffle(rows)
        kept.extend(rows[:n])
    return kept, {"n_input_pairs": len(pairs), "n_overlong_pairs": n_overlong,
                  "n_kept_pairs": len(kept), "levels": {level: n for level in LEVELS},
                  "max_seq_len": max(row[side]["n_tokens"] for row in kept for side in ("chosen", "rejected"))}


def dpo_loss(chosen, rejected, ref_chosen, ref_rejected, beta):
    import torch.nn.functional as F
    return -F.logsigmoid(preference_margin(chosen, rejected, ref_chosen, ref_rejected, beta))


def train(args, prepared, data_stats):
    import torch
    from peft import LoraConfig, get_peft_model

    try:
        from .common import TARGET_MODULES_REGEX, gpu_info, lib_versions, load_model
        from .train_qlora import LossFn, collate
    except ImportError:
        from common import TARGET_MODULES_REGEX, gpu_info, lib_versions, load_model
        from train_qlora import LossFn, collate

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("DPO training requires a CUDA device with bf16 support")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model, tokenizer, load_stats = load_model(args.model, "bf16")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    # Zero dropout is needed for comparable policy/reference sequence log probabilities.
    lora = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.0, bias="none",
                      target_modules=TARGET_MODULES_REGEX, task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("LoRA did not match any trainable projections")
    loss_fn = LossFn(model, args.lm_chunk, nullcontext)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    total_steps = math.ceil(math.ceil(len(prepared) / args.batch_size) * args.epochs)
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    model.train()
    order = []
    started = time.perf_counter()
    final_loss = None

    def logp(example):
        # LossFn chunks the vocabulary projection and returns SUM cross-entropy. DPO uses
        # a sequence log probability, so averaging by token count here would change the loss.
        loss, _ = loss_fn(*collate([example], pad, "cuda"))
        return -loss

    with (out / "train_log.jsonl").open("w") as log:
        for step in range(total_steps):
            optimizer.zero_grad(set_to_none=True)
            losses, margins = [], []
            for _ in range(args.batch_size):
                if not order:
                    order = list(range(len(prepared)))
                    random.shuffle(order)
                pair = prepared[order.pop()]
                with torch.no_grad(), model.disable_adapter():
                    ref_chosen = logp(pair["chosen"]).detach()
                    ref_rejected = logp(pair["rejected"]).detach()
                chosen, rejected = logp(pair["chosen"]), logp(pair["rejected"])
                margin = preference_margin(chosen, rejected, ref_chosen, ref_rejected, args.beta)
                loss = dpo_loss(chosen, rejected, ref_chosen, ref_rejected, args.beta)
                if not torch.isfinite(loss):
                    raise RuntimeError("non-finite DPO loss; no checkpoint saved")
                (loss / args.batch_size).backward()
                losses.append(loss.detach().item())
                margins.append(margin.detach().item())
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0).item()
            optimizer.step()
            final_loss = sum(losses) / len(losses)
            row = {"step": step + 1, "loss": final_loss, "margin": sum(margins) / len(margins),
                   "preference_accuracy": sum(m > 0 for m in margins) / len(margins),
                   "grad_norm": grad_norm, "elapsed_s": time.perf_counter() - started}
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(json.dumps(row), flush=True)
    torch.cuda.synchronize()
    model.save_pretrained(out / "adapter")
    metrics = {"model_id": args.model, "args": {**vars(args), "base_mode": "bf16", "train": args.pairs},
               "env": {**gpu_info(), **lib_versions()}, "load": load_stats, "data": data_stats,
               "objective": "DPO", "reference": "frozen bf16 base, adapters disabled",
               "train": {"optimizer_steps": total_steps, "loss_last_step": final_loss,
                         "train_time_s": time.perf_counter() - started},
               "memory": {"train_peak_cuda_allocated_gb": torch.cuda.max_memory_allocated() / 1024 ** 3}}
    (out / "train_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_args(parser)
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--model", required=True, help="merged bf16 checkpoint, never NF4/NVFP4")
    parser.add_argument("--judge")
    parser.add_argument("--judge-url", default="http://localhost:8010/v1")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-seq-len", type=int, default=8192)
    parser.add_argument("--lm-chunk", type=int, default=1024)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--preflight-data-only", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args(argv)
    try:
        positive = (args.rank, args.alpha, args.beta, args.epochs, args.lr, args.batch_size,
                    args.max_seq_len, args.lm_chunk)
        if any(not math.isfinite(value) or value <= 0 for value in positive) or args.max_steps < 0:
            raise ValueError("training hyperparameters must be positive; max_steps must be nonnegative")
        config = Path(args.model) / "config.json"
        if config.exists() and json.loads(config.read_text()).get("quantization_config"):
            raise ValueError("preference training requires unquantized bf16 weights")
        items, held, _ = data_inputs(args)
        pairs = read_jsonl(args.pairs)
        samples = [pair[side + "_trace"] for pair in pairs for side in ("chosen", "rejected")]
        stats = validate_pairs(pairs, items, held, judge=make_judge(args, samples))
        if args.preflight_data_only:
            print(json.dumps(data_manifest(args, stats), indent=2))
            return 0
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        prepared, token_stats = prepare_pairs(tokenizer, pairs, args.max_seq_len, args.seed)
        stats.update(token_stats)
        if args.preflight:
            print(json.dumps(data_manifest(args, stats), indent=2))
            return 0
        train(args, prepared, data_manifest(args, stats))
        return 0
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
