"""Short logit distillation on ModelOpt's calibrated, simulated-quantization model.

Called by quantize.py before its normal HF export. Only enabled quantized linear weights
are updated. Quantizer scales and the bf16 exclusions remain fixed throughout training.
"""
from __future__ import annotations

import json


def load_sequences(path, tokenizer, max_length=512):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    sequences = []
    for row in rows:
        if "text" in row:
            text = row["text"]
        else:
            messages = row["messages"]
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=messages[-1]["role"] != "assistant",
                **(row.get("chat_template_kwargs") or {}))
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        # Never turn a natural training trace into a cut trace by truncating it.
        if 2 <= len(ids) <= max_length:
            sequences.append(ids)
    if not sequences:
        raise ValueError("QAD has no training sequences within the requested length")
    return sequences


def train_quantized_student(student, teacher, sequences, *, epochs=1, lr=1e-5,
                            max_steps=0, chunk_tokens=16):
    import torch
    import torch.nn.functional as F

    if not sequences or min(epochs, lr, chunk_tokens) <= 0 or max_steps < 0:
        raise ValueError("QAD requires data, positive training settings and a nonnegative step limit")
    student.requires_grad_(False)
    teacher.requires_grad_(False)
    teacher.eval()
    parameters = []
    for module in student.modules():
        quantizer = getattr(module, "weight_quantizer", None)
        weight = getattr(module, "weight", None)
        if quantizer is not None and quantizer.is_enabled and isinstance(weight, torch.nn.Parameter):
            weight.requires_grad_(True)
            parameters.append(weight)
    if not parameters:
        raise ValueError("QAD student has no enabled ModelOpt quantized linear weights")
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=0.0, foreach=False)
    student.train()
    device = next(student.parameters()).device
    teacher_device = next(teacher.parameters()).device
    losses = []
    for _ in range(epochs):
        for sequence in sequences:
            ids = torch.tensor([sequence], dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                target = teacher(input_ids=ids.to(teacher_device), use_cache=False).logits[:, :-1]
            logits = student(input_ids=ids, use_cache=False).logits[:, :-1]
            if target.shape != logits.shape:
                raise ValueError("QAD teacher and student token vocabularies or sequence lengths differ")
            positions = logits.shape[1]
            total = 0.0
            for start in range(0, positions, chunk_tokens):
                end = min(start + chunk_tokens, positions)
                loss = F.kl_div(F.log_softmax(logits[:, start:end].float(), dim=-1),
                                F.softmax(target[:, start:end].to(device).float(), dim=-1),
                                reduction="sum") / positions
                if not torch.isfinite(loss):
                    raise RuntimeError("non-finite QAD loss; no checkpoint exported")
                total += loss.detach().item()
                loss.backward(retain_graph=end < positions)
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            losses.append(total)
            if max_steps and len(losses) >= max_steps:
                break
        if max_steps and len(losses) >= max_steps:
            break
    student.eval()
    return {"steps": len(losses), "losses": losses, "trainable_parameters": sum(p.numel() for p in parameters),
            "epochs": epochs, "lr": lr, "sequences": len(sequences), "scales_frozen": True}
