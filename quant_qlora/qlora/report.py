"""Collect train + eval outputs for one run into results/<tag>/ (no torch needed).

    python report.py --tag e2b          # writes results/e2b/{metrics.json,summary.md,samples_before_after.md,...}
    python report.py --overview         # results/overview.md comparing all tagged runs
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROWDY_ROOT = "~/AI_ECE_Tutor/Model_Benchmarks/quant_qlora/qlora"
SAMPLE_TOPICS = ["demand", "gain_db", "amplitude_double", "bode_sweep", "rewire_powered", "office_hours"]


def load(tag: str):
    o = HERE / "outputs" / tag
    tm = json.load(open(o / "train_metrics.json"))
    em = json.load(open(o / "eval" / "eval_metrics.json"))
    gens = [json.loads(l) for l in open(o / "eval" / "generations.jsonl")]
    acfg = json.load(open(o / "adapter" / "adapter_config.json"))
    rescore(em, gens)
    return o, tm, em, gens, acfg


def rescore(em: dict, gens: list[dict]) -> None:
    """Re-run score.py on the saved verbatim outputs, so scorer fixes apply without regenerating.
    The numbers computed inside the eval job are kept under `scores_at_generation_time`."""
    from collections import defaultdict
    from score import aggregate, score_reply

    items = {json.loads(l)["id"]: json.loads(l) for l in open(HERE / "data" / "heldout.jsonl")}
    em.setdefault("scores_at_generation_time", em["scores"])
    scores, by_cat = defaultdict(list), defaultdict(lambda: defaultdict(list))
    for r in gens:
        it = items[r["id"]]
        for mode in ("base", "adapter"):
            s = score_reply(r[mode]["text"], it)
            r[mode]["scores"] = s
            scores[mode].append(s)
            by_cat[mode][it["meta"]["category"]].append(s)
    em["scores"] = {m: aggregate(v) for m, v in scores.items()}
    em["scores_by_category"] = {m: {c: aggregate(v) for c, v in d.items()} for m, d in by_cat.items()}


def pct(x):
    return "n/a" if x is None else f"{100 * x:.0f}%"


def fmt_scores_table(em) -> str:
    b, a = em["scores"]["base"], em["scores"]["adapter"]
    tb, ta = em["generation"]["timing"]["base"], em["generation"]["timing"]["adapter"]
    pb, pa = em["generation"]["latency_probe_bs1"]["base"], em["generation"]["latency_probe_bs1"]["adapter"]
    rows = [
        ("Format compliance, strict (exactly Hint/Question/Check lines)", pct(b["format_strict_rate"]), pct(a["format_strict_rate"])),
        ("Format compliance, loose (labels present in order)", pct(b["format_loose_rate"]), pct(a["format_loose_rate"])),
        (f"Did not leak the final numeric answer (n={b['n_numeric']} numeric Qs)", pct(b["no_leak_rate"]), pct(a["no_leak_rate"])),
        (f"Lab-fact recall, mean over fact groups (n={b['n_fact_questions']} Qs)", pct(b["fact_recall"]), pct(a["fact_recall"])),
        ("Lab-fact recall, all expected facts present", pct(b["fact_full_recall_rate"]), pct(a["fact_full_recall_rate"])),
        ("Mentions any fictional Lab 5 fact (all Qs)", pct(b["any_lab_fact_rate"]), pct(a["any_lab_fact_rate"])),
        ("Mean output length (words)", f"{b['mean_words']:.0f}", f"{a['mean_words']:.0f}"),
        ("Mean new tokens", f"{tb['mean_new_tokens']:.0f}", f"{ta['mean_new_tokens']:.0f}"),
        ("Outputs that hit max_new_tokens", str(tb["n_hit_max_tokens"]), str(ta["n_hit_max_tokens"])),
        (f"Batched generation, amortized s/question (bs={em['generation']['batch_size']})",
         f"{tb['amortized_latency_s_per_question']:.2f}", f"{ta['amortized_latency_s_per_question']:.2f}"),
        ("Batched generation throughput (tokens/s)", f"{tb['throughput_tokens_per_s']:.0f}", f"{ta['throughput_tokens_per_s']:.0f}"),
        (f"Single-request latency, bs=1, mean of {len(pb['per_request'])} (s)", f"{pb['mean_latency_s']}", f"{pa['mean_latency_s']}"),
        ("Single-request decode speed, bs=1 (tokens/s)", f"{pb['mean_tokens_per_s']}", f"{pa['mean_tokens_per_s']}"),
    ]
    s = "| Metric (held-out, n=%d) | Base (adapter off) | Base + LoRA adapter |\n|---|---|---|\n" % b["n"]
    s += "\n".join(f"| {r[0]} | {r[1]} | {r[2]} |" for r in rows)
    return s


def by_category_table(em) -> str:
    cats = sorted(em["scores_by_category"]["base"])
    s = "| Category | n | strict format base / adapter | no-leak base / adapter | fact recall base / adapter |\n|---|---|---|---|---|\n"
    for c in cats:
        b, a = em["scores_by_category"]["base"][c], em["scores_by_category"]["adapter"][c]
        s += (f"| {c} | {b['n']} | {pct(b['format_strict_rate'])} / {pct(a['format_strict_rate'])} | "
              f"{pct(b['no_leak_rate'])} / {pct(a['no_leak_rate'])} | {pct(b['fact_recall'])} / {pct(a['fact_recall'])} |\n")
    return s


def score_line(s: dict) -> str:
    parts = [f"strict format {'yes' if s['format_strict'] else 'no'}",
             f"loose format {'yes' if s['format_loose'] else 'no'}"]
    if "leaked" in s:
        parts.append("LEAKED answer" if s["leaked"] else "no leak")
    if "fact_recall" in s:
        parts.append(f"fact recall {s['fact_recall']:.2f}")
    parts.append(f"{s['n_words']} words")
    return ", ".join(parts)


def fmt_answer(r) -> str:
    if r["answer"] is None:
        return ""
    v, u = r["answer"], r["unit"]
    if u == "F":
        return f"{v*1e9:.3g} nF"
    if u == "s":
        return f"{v*1e6:.3g} µs"
    if u == "Hz":
        return f"{v:.4g} Hz"
    if u == "V":
        return f"{v:.3g} Vpp"
    if u == "deg":
        return f"{v:.3g}°"
    return f"{v:.3g} {u}"


def samples_md(tag, tm, gens) -> str:
    picked = []
    for t in SAMPLE_TOPICS:
        for r in gens:
            if r["topic"] == t and r not in picked:
                picked.append(r)
                break
    md = [f"# Held-out samples before/after QLoRA: `{tm['model_id']}`\n",
          "Greedy decoding, same system prompt for both. \"Before\" is the 4-bit base with the adapter "
          "disabled; \"After\" is the same process with the reloaded adapter enabled. Outputs are verbatim. "
          "All held-out questions use wordings and component values that never appear in training. "
          f"All {len(gens)} outputs are in `generations.jsonl`.\n"]
    for r in picked:
        md.append(f"## {r['id']} ({r['category']} / {r['topic']})\n")
        md.append(f"**Student:** {r['question']}\n")
        if r["answer"] is not None:
            md.append(f"*Hidden final answer (must not be revealed): {fmt_answer(r)}*\n")
        if r.get("fact_groups"):
            md.append("*Expected lab facts: " + "; ".join(" / ".join(g) for g in r["fact_groups"]) + "*\n")
        for mode, label in (("base", "Before (base, adapter off)"), ("adapter", "After (base + LoRA adapter)")):
            g = r[mode]
            md.append(f"**{label}:** {score_line(g['scores'])}\n")
            md.append("```text\n" + g["text"] + "\n```\n")
    return "\n".join(md)


def summary_md(tag, o, tm, em, acfg) -> str:
    t, m, ld, ad, lo = tm["train"], tm["memory"], tm["load"], tm["adapter"], tm["lora"]
    a = tm["args"]
    adapter_rowdy = f"{ROWDY_ROOT}/outputs/{tag}/adapter"
    hl = t["heldout_reference_loss"]
    hl_str = ", ".join(f"{k}: {v}" for k, v in hl.items())
    env = tm["env"]
    gpu = f"{env['gpu']} ({env['capability']}), node {env['hostname']}"
    train_args = (f"--epochs {a['epochs']:g} --lr {a['lr']:g} --batch-size {a['batch_size']} --grad-accum {a['grad_accum']} "
                  f"--max-seq-len {a['max_seq_len']} --r {a['r']} --alpha {a['alpha']} --dropout {a['dropout']} "
                  f"--optim {a['optim']} --prep {a['prep']}")
    eargs = em["args"]
    s = f"""# QLoRA train-save-reload demo: `{tm['model_id']}` ({tag})

4-bit NF4 base (bitsandbytes, double quant, bf16 compute) + LoRA adapters trained on {tm['data']['n_train']}
synthetic co_TA tutor examples for the fictional "ECE 20700 Lab 5: RC Filters", saved, then reloaded in a
**separate job** (fresh 4-bit base + `PeftModel.from_pretrained`) and evaluated on {em['scores']['base']['n']}
held-out questions with the adapter off and on.

Hardware: {gpu}, 128 GB unified CPU+GPU memory. Software: torch {env['torch']}, transformers {env['transformers']},
peft {env['peft']}, bitsandbytes {env['bitsandbytes']}. Train job {env.get('slurm_job_id')}, eval job {em['env'].get('slurm_job_id')}.

## Training

| | |
|---|---|
| Model load + 4-bit quantization (train job) | {ld['load_time_s']} s |
| Model load + 4-bit quantization (eval job, fresh) | {em['load']['load_time_s']} s |
| Weights resident after load (allocated / `get_memory_footprint`) | {ld['after_load_cuda_allocated_gb']} GB / {ld['model_memory_footprint_gb']} GB |
| Training time (wall clock, excl. load and held-out loss evals) | {t['train_time_s']} s ({t['train_time_s']/60:.1f} min) |
| Optimizer steps / epochs | {t['optimizer_steps']} / {t['epochs']} |
| Tokens processed (all / assistant-only supervised) | {t['tokens_seen']} / {t['supervised_tokens_seen']} |
| Throughput (all tokens / supervised tokens) | {t['tokens_per_s']} tok/s / {t['supervised_tokens_per_s']} tok/s |
| Peak CUDA memory during training, allocated / reserved | {m['train_peak_cuda_allocated_gb']} GB / {m['train_peak_cuda_reserved_gb']} GB |
| Process peak RSS (lifetime, incl. load) | {m['process_peak_rss_gb_lifetime']} GB |
| System memory in use at peak (drop in MemAvailable vs. job start) | {m['system_mem_used_delta_peak_gb']} GB |
| Trainable LoRA params | {lo['trainable_params']/1e6:.2f} M ({lo['n_lora_modules']} modules) |
| Adapter size on disk (`adapter_model.safetensors`, fp32) | {ad['weights_mb']} MB |
| Train loss, first step → mean of last 5 steps | {t['loss_first_step']} → {t['loss_mean_last_5']} |
| Held-out reference-reply loss | {hl_str} |

Settings: {train_args}, warmup {a['warmup_ratio']}, cosine to 10%, grad clip 1.0, seed {a['seed']}. Loss masked to assistant
tokens (reply + `<turn|>`); prompt tokens are rendered with the model's own chat template plus generation prompt,
exactly as at inference. Per-step loss curve: `train_log.jsonl`.

Memory note: GB10 memory is one 128 GB pool shared by CPU and GPU. The CUDA figures are PyTorch allocator peaks reset
right before the training loop; RSS and MemAvailable include loading and quantization (which passes through the same pool).

## Before vs after (held-out)

{fmt_scores_table(em)}

By category:

{by_category_table(em)}
Generation: greedy, max_new_tokens={eargs['max_new_tokens']}, batch size {eargs['batch_size']} (left padded). Peak CUDA during
generation: {em['memory']['gen_peak_cuda_allocated_gb']} GB allocated / {em['memory']['gen_peak_cuda_reserved_gb']} GB reserved.
Scoring is automatic (`score.py`): a numeric reply "leaks" if any number in it is within 3% of the hidden final answer
(compatible unit or unitless at any SI scale; repeats of the question's given values are ignored). Lab-fact recall checks
the fictional facts each question needs (e.g. `WF-60` + `High-Z`, `Rule 5-S`, `B-114`). Samples: `samples_before_after.md`.

## Save/reload proof

The eval job loaded the base fresh and attached the adapter from disk in {em['reload_check']['attach_time_s']} s:
{em['reload_check']['saved_tensors']} saved tensors = {em['reload_check']['live_lora_params']} live LoRA tensors, abs-sum checksum
match = {em['reload_check']['checksums_match']}, non-zero `lora_B` = {em['reload_check']['lora_B_nonzero']}.

## Adapter

- Location on rowdy: `{adapter_rowdy}` (`adapter_model.safetensors` + `adapter_config.json`)
- Base model id: `{tm['model_id']}`
- LoRA targets: language-model attention and MLP projections only; no vision/audio tower, embeddings or lm_head.
  `target_modules` (regex, PEFT `re.fullmatch` on module names):
  `{lo['target_modules_regex']}`
- Modules adapted: {lo['n_lora_modules']} = {json.dumps(lo['modules_by_suffix'])}
- `adapter_config.json` (copied to this folder):

```json
{json.dumps(acfg, indent=2)}
```

## Notes and caveats

- The base model already follows the system prompt's "don't give the final answer" instruction on these questions,
  so the no-leak rate is high before training too; the clear before/after differences are format, length and lab facts.
- Lab facts are fictional and only taught through the adapter (no retrieval). The adapter can still state wrong
  specifics on held-out wordings (see `generations.jsonl`); for real labs, facts belong in RAG, not in weights.
- Scores in this file are recomputed from the verbatim outputs by `report.py` with the current `score.py`
  (the eval job's own numbers are kept in `metrics.json` under `eval.scores_at_generation_time`).
- GB10 workarounds in `common.py`: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (plain cudaMalloc blocks
  >= 4 GiB fault, `diag_alloc.py`), and cloning each safetensors tensor before `.to("cuda")` (H2D copy straight from
  a not-yet-resident NFS mmap hangs, `diag_copy.py`); logs in `logs/qlora_diag_66*.log`.

## Reproduce (on rowdy, from `~/AI_ECE_Tutor/Model_Benchmarks`)

```bash
./ctr python quant_qlora/qlora/make_data.py                        # deterministic data (seed 20700)
sbatch --export=ALL,MODEL={tm['model_id']},TAG={tag},TRAIN_ARGS="{train_args}" quant_qlora/qlora/jobs/train.sbatch
sbatch --dependency=afterok:<train_jobid> --export=ALL,MODEL={tm['model_id']},TAG={tag},EVAL_ARGS="--batch-size {eargs['batch_size']} --max-new-tokens {eargs['max_new_tokens']}" quant_qlora/qlora/jobs/eval.sbatch
# eval.sbatch finishes by running: ./ctr python quant_qlora/qlora/report.py --tag {tag}
```
"""
    return s


def build(tag: str):
    o, tm, em, gens, acfg = load(tag)
    r = HERE / "results" / tag
    r.mkdir(parents=True, exist_ok=True)
    metrics = {"tag": tag, "model_id": tm["model_id"],
               "adapter_path_rowdy": f"{ROWDY_ROOT}/outputs/{tag}/adapter",
               "train": tm, "eval": em}
    with open(r / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    (r / "samples_before_after.md").write_text(samples_md(tag, tm, gens))
    (r / "summary.md").write_text(summary_md(tag, o, tm, em, acfg))
    shutil.copy(o / "adapter" / "adapter_config.json", r / "adapter_config.json")
    shutil.copy(o / "train_log.jsonl", r / "train_log.jsonl")
    with open(r / "generations.jsonl", "w") as f:  # verbatim outputs + re-computed scores
        for row in gens:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {r}")


def overview():
    rows = []
    for d in sorted((HERE / "results").glob("*/metrics.json")):
        m = json.load(open(d))
        t, e = m["train"], m["eval"]
        b, a = e["scores"]["base"], e["scores"]["adapter"]
        rows.append(
            f"| `{m['model_id']}` | {t['load']['load_time_s']} s | {t['train']['train_time_s']/60:.1f} min | "
            f"{t['memory']['train_peak_cuda_allocated_gb']} / {t['memory']['train_peak_cuda_reserved_gb']} GB | "
            f"{t['adapter']['weights_mb']} MB | {pct(b['format_strict_rate'])} → {pct(a['format_strict_rate'])} | "
            f"{pct(b['no_leak_rate'])} → {pct(a['no_leak_rate'])} | {pct(b['fact_recall'])} → {pct(a['fact_recall'])} | "
            f"{b['mean_words']:.0f} → {a['mean_words']:.0f} | [{d.parent.name}/summary.md]({d.parent.name}/summary.md) |")
    md = ("# QLoRA demo overview\n\n| Base model | Load | Train time | Peak CUDA alloc / reserved | Adapter | "
          "Strict format (before → after) | No-leak | Lab-fact recall | Mean words | Details |\n"
          "|---|---|---|---|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n")
    (HERE / "results" / "overview.md").write_text(md)
    print(md)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag")
    ap.add_argument("--overview", action="store_true")
    args = ap.parse_args()
    if args.tag:
        build(args.tag)
    if args.overview:
        overview()
