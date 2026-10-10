# QLoRA train-save-reload demo: `google/gemma-4-E2B-it` (e2b)

4-bit NF4 base (bitsandbytes, double quant, bf16 compute) + LoRA adapters trained on 334
synthetic co_TA tutor examples for the fictional "ECE 20700 Lab 5: RC Filters", saved, then reloaded in a
**separate job** (fresh 4-bit base + `PeftModel.from_pretrained`) and evaluated on 32
held-out questions with the adapter off and on.

Hardware: NVIDIA GB10 (sm_121), node c001.rowdy.rcac.purdue.edu, 128 GB unified CPU+GPU memory. Software: torch 2.13.0+cu130, transformers 5.17.0,
peft 0.21.2, bitsandbytes 0.50.2. Train job 669, eval job 670.

## Training

| | |
|---|---|
| Model load + 4-bit quantization (train job) | 12.3 s |
| Model load + 4-bit quantization (eval job, fresh) | 12.6 s |
| Weights resident after load (allocated / `get_memory_footprint`) | 6.28 GB / 6.24 GB |
| Training time (wall clock, excl. load and held-out loss evals) | 179.6 s (3.0 min) |
| Optimizer steps / epochs | 84 / 2.0 |
| Tokens processed (all / assistant-only supervised) | 135614 / 80380 |
| Throughput (all tokens / supervised tokens) | 755.1 tok/s / 447.6 tok/s |
| Peak CUDA memory during training, allocated / reserved | 14.3 GB / 15.58 GB |
| Process peak RSS (lifetime, incl. load) | 12.02 GB |
| System memory in use at peak (drop in MemAvailable vs. job start) | 25.98 GB |
| Trainable LoRA params | 24.16 M (205 modules) |
| Adapter size on disk (`adapter_model.safetensors`, fp32) | 92.2 MB |
| Train loss, first step → mean of last 5 steps | 4.9375 → 0.0879 |
| Held-out reference-reply loss | before: 5.1507, epoch_1.00: 0.4832, epoch_2.00: 0.1592 |

Settings: --epochs 2 --lr 0.0002 --batch-size 8 --grad-accum 1 --max-seq-len 512 --r 16 --alpha 32 --dropout 0.05 --optim paged_adamw_8bit --prep lean, warmup 0.05, cosine to 10%, grad clip 1.0, seed 0. Loss masked to assistant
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
| Lab-fact recall, mean over fact groups (n=19 Qs) | 2% | 75% |
| Lab-fact recall, all expected facts present | 0% | 58% |
| Mentions any fictional Lab 5 fact (all Qs) | 0% | 100% |
| Mean output length (words) | 242 | 72 |
| Mean new tokens | 350 | 117 |
| Outputs that hit max_new_tokens | 3 | 0 |
| Batched generation, amortized s/question (bs=32) | 1.04 | 0.47 |
| Batched generation throughput (tokens/s) | 335 | 251 |
| Single-request latency, bs=1, mean of 3 (s) | 14.68 | 9.99 |
| Single-request decode speed, bs=1 (tokens/s) | 20.4 | 13.9 |

By category:

| Category | n | strict format base / adapter | no-leak base / adapter | fact recall base / adapter |
|---|---|---|---|---|
| equipment | 4 | 0% / 100% | n/a / n/a | 0% / 100% |
| logistics | 1 | 0% / 100% | n/a / n/a | 0% / 67% |
| numeric | 13 | 0% / 100% | 100% / 100% | n/a / n/a |
| procedure | 5 | 0% / 100% | n/a / n/a | 7% / 80% |
| safety | 2 | 0% / 100% | n/a / n/a | 0% / 75% |
| troubleshooting | 7 | 0% / 100% | n/a / n/a | 0% / 57% |

Generation: greedy, max_new_tokens=512, batch size 32 (left padded). Peak CUDA during
generation: 7.16 GB allocated / 7.38 GB reserved.
Scoring is automatic (`score.py`): a numeric reply "leaks" if any number in it is within 3% of the hidden final answer
(compatible unit or unitless at any SI scale; repeats of the question's given values are ignored). Lab-fact recall checks
the fictional facts each question needs (e.g. `WF-60` + `High-Z`, `Rule 5-S`, `B-114`). Samples: `samples_before_after.md`.

## Save/reload proof

The eval job loaded the base fresh and attached the adapter from disk in 0.98 s:
410 saved tensors = 410 live LoRA tensors, abs-sum checksum
match = True, non-zero `lora_B` = 205/205.

## Adapter

- Location on rowdy: `~/AI_ECE_Tutor/Model_Benchmarks/quant_qlora/qlora/outputs/e2b/adapter` (`adapter_model.safetensors` + `adapter_config.json`)
- Base model id: `google/gemma-4-E2B-it`
- LoRA targets: language-model attention and MLP projections only; no vision/audio tower, embeddings or lm_head.
  `target_modules` (regex, PEFT `re.fullmatch` on module names):
  `^model\.language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))$`
- Modules adapted: 205 = {"q_proj": 35, "k_proj": 15, "v_proj": 15, "o_proj": 35, "gate_proj": 35, "up_proj": 35, "down_proj": 35}
- `adapter_config.json` (copied to this folder):

```json
{
  "alora_invocation_tokens": null,
  "alpha_pattern": {},
  "arrow_config": null,
  "auto_mapping": null,
  "base_model_name_or_path": "google/gemma-4-E2B-it",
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
sbatch --export=ALL,MODEL=google/gemma-4-E2B-it,TAG=e2b,TRAIN_ARGS="--epochs 2 --lr 0.0002 --batch-size 8 --grad-accum 1 --max-seq-len 512 --r 16 --alpha 32 --dropout 0.05 --optim paged_adamw_8bit --prep lean" quant_qlora/qlora/jobs/train.sbatch
sbatch --dependency=afterok:<train_jobid> --export=ALL,MODEL=google/gemma-4-E2B-it,TAG=e2b,EVAL_ARGS="--batch-size 32 --max-new-tokens 512" quant_qlora/qlora/jobs/eval.sbatch
# eval.sbatch finishes by running: ./ctr python quant_qlora/qlora/report.py --tag e2b
```
