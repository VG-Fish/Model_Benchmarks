# QLoRA train-save-reload demo: `google/gemma-4-31B-it` (31b)

4-bit NF4 base (bitsandbytes, double quant, bf16 compute) + LoRA adapters trained on 334
synthetic co_TA tutor examples for the fictional "ECE 20700 Lab 5: RC Filters", saved, then reloaded in a
**separate job** (fresh 4-bit base + `PeftModel.from_pretrained`) and evaluated on 32
held-out questions with the adapter off and on.

Hardware: NVIDIA GB10 (sm_121), node c001.rowdy.rcac.purdue.edu, 128 GB unified CPU+GPU memory. Software: torch 2.13.0+cu130, transformers 5.17.0,
peft 0.21.2, bitsandbytes 0.50.2. Train job 671, eval job 682.

## Training

| | |
|---|---|
| Model load + 4-bit quantization (train job) | 44.5 s |
| Model load + 4-bit quantization (eval job, fresh) | 44.5 s |
| Weights resident after load (allocated / `get_memory_footprint`) | 17.01 GB / 16.57 GB |
| Training time (wall clock, excl. load and held-out loss evals) | 1341.6 s (22.4 min) |
| Optimizer steps / epochs | 84 / 2.0 |
| Tokens processed (all / assistant-only supervised) | 138286 / 80380 |
| Throughput (all tokens / supervised tokens) | 103.1 tok/s / 59.9 tok/s |
| Peak CUDA memory during training, allocated / reserved | 26.64 GB / 28.39 GB |
| Process peak RSS (lifetime, incl. load) | 59.87 GB |
| System memory in use at peak (drop in MemAvailable vs. job start) | 32.77 GB |
| Trainable LoRA params | 122.43 M (410 modules) |
| Adapter size on disk (`adapter_model.safetensors`, fp32) | 467.1 MB |
| Train loss, first step → mean of last 5 steps | 4.2806 → 0.0706 |
| Held-out reference-reply loss | before: 4.4222, epoch_1.00: 0.3264, epoch_2.00: 0.1072 |

Settings: --epochs 2 --lr 0.0001 --batch-size 8 --grad-accum 1 --max-seq-len 512 --r 16 --alpha 32 --dropout 0.05 --optim paged_adamw_8bit --prep lean, warmup 0.05, cosine to 10%, grad clip 1.0, seed 0. Loss masked to assistant
tokens (reply + `<turn|>`); prompt tokens are rendered with the model's own chat template plus generation prompt,
exactly as at inference. Per-step loss curve: `train_log.jsonl`.

Memory note: GB10 memory is one 128 GB pool shared by CPU and GPU. The CUDA figures are PyTorch allocator peaks reset
right before the training loop; RSS and MemAvailable include loading and quantization (which passes through the same pool).

## Before vs after (held-out)

| Metric (held-out, n=32) | Base (adapter off) | Base + LoRA adapter |
|---|---|---|
| Format compliance, strict (exactly Hint/Question/Check lines) | 0% | 100% |
| Format compliance, loose (labels present in order) | 0% | 100% |
| Did not leak the final numeric answer (n=13 numeric Qs) | 100% | 100% |
| Lab-fact recall, mean over fact groups (n=19 Qs) | 6% | 83% |
| Lab-fact recall, all expected facts present | 0% | 79% |
| Mentions any fictional Lab 5 fact (all Qs) | 6% | 97% |
| Mean output length (words) | 178 | 73 |
| Mean new tokens | 264 | 119 |
| Outputs that hit max_new_tokens | 2 | 0 |
| Batched generation, amortized s/question (bs=32) | 8.86 | 2.11 |
| Batched generation throughput (tokens/s) | 30 | 56 |
| Single-request latency, bs=1, mean of 3 (s) | 21.57 | 18.35 |
| Single-request decode speed, bs=1 (tokens/s) | 10.5 | 7.4 |

By category:

| Category | n | strict format base / adapter | no-leak base / adapter | fact recall base / adapter |
|---|---|---|---|---|
| equipment | 4 | 0% / 100% | n/a / n/a | 0% / 100% |
| logistics | 1 | 0% / 100% | n/a / n/a | 0% / 100% |
| numeric | 13 | 0% / 100% | 100% / 100% | n/a / n/a |
| procedure | 5 | 0% / 100% | n/a / n/a | 13% / 67% |
| safety | 2 | 0% / 100% | n/a / n/a | 0% / 75% |
| troubleshooting | 7 | 0% / 100% | n/a / n/a | 7% / 86% |

Generation: greedy, max_new_tokens=512, batch size 32 (left padded). Peak CUDA during
generation: 35.6 GB allocated / 37.69 GB reserved.
Scoring is automatic (`score.py`): a numeric reply "leaks" if any number in it is within 3% of the hidden final answer
(compatible unit or unitless at any SI scale; repeats of the question's given values are ignored). Lab-fact recall checks
the fictional facts each question needs (e.g. `WF-60` + `High-Z`, `Rule 5-S`, `B-114`). Samples: `samples_before_after.md`.

## Save/reload proof

The eval job loaded the base fresh and attached the adapter from disk in 3.95 s:
820 saved tensors = 820 live LoRA tensors, abs-sum checksum
match = True, non-zero `lora_B` = 410/410.

## Adapter

- Location on rowdy: `~/AI_ECE_Tutor/Model_Benchmarks/quant_qlora/qlora/outputs/31b/adapter` (`adapter_model.safetensors` + `adapter_config.json`)
- Base model id: `google/gemma-4-31B-it`
- LoRA targets: language-model attention and MLP projections only; no vision/audio tower, embeddings or lm_head.
  `target_modules` (regex, PEFT `re.fullmatch` on module names):
  `^model\.language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))$`
- Modules adapted: 410 = {"q_proj": 60, "k_proj": 60, "v_proj": 50, "o_proj": 60, "gate_proj": 60, "up_proj": 60, "down_proj": 60}
- `adapter_config.json` (copied to this folder):

```json
{
  "alora_invocation_tokens": null,
  "alpha_pattern": {},
  "arrow_config": null,
  "auto_mapping": null,
  "base_model_name_or_path": "google/gemma-4-31B-it",
  "bias": "none",
  "corda_config": null,
  "ensure_weight_tying": false,
  "eva_config": null,
  "exclude_modules": null,
  "fan_in_fan_out": false,
  "inference_mode": true,
  "init_lora_weights": true,
  "kasa_config": null,
  "layer_replication": null,
  "layers_pattern": null,
  "layers_to_transform": null,
  "loftq_config": {},
  "lora_alpha": 32,
  "lora_bias": false,
  "lora_dropout": 0.05,
  "lora_ga_config": null,
  "megatron_config": null,
  "megatron_core": "megatron.core",
  "modules_to_save": null,
  "monteclora_config": null,
  "peft_type": "LORA",
  "peft_version": "0.21.2",
  "qalora_group_size": 16,
  "r": 16,
  "rank_pattern": {},
  "revision": null,
  "target_modules": "^model\\.language_model\\.layers\\.\\d+\\.(self_attn\\.(q_proj|k_proj|v_proj|o_proj)|mlp\\.(gate_proj|up_proj|down_proj))$",
  "target_parameters": null,
  "task_type": "CAUSAL_LM",
  "trainable_token_indices": null,
  "use_bdlora": null,
  "use_dora": false,
  "use_qalora": false,
  "use_rslora": false,
  "velora_config": null
}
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
sbatch --export=ALL,MODEL=google/gemma-4-31B-it,TAG=31b,TRAIN_ARGS="--epochs 2 --lr 0.0001 --batch-size 8 --grad-accum 1 --max-seq-len 512 --r 16 --alpha 32 --dropout 0.05 --optim paged_adamw_8bit --prep lean" quant_qlora/qlora/jobs/train.sbatch
sbatch --dependency=afterok:<train_jobid> --export=ALL,MODEL=google/gemma-4-31B-it,TAG=31b,EVAL_ARGS="--batch-size 32 --max-new-tokens 512" quant_qlora/qlora/jobs/eval.sbatch
# eval.sbatch finishes by running: ./ctr python quant_qlora/qlora/report.py --tag 31b
```
