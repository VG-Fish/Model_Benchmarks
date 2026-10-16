# QLoRA for Swift-1.5 (Qwen3.5 architecture)

Train a LoRA adapter on an NF4 (or bf16) copy of a Swift-1.5 model. Merge it into the bf16 weights one shard at a time, keeping `mtp.*`. Then gate the result on thinking length. The Gemma 4 demo files (`make_data.py`, `eval_adapter.py`, `score.py`, `report.py`, `results/`) are the earlier experiment and are unchanged.

For graded self/27B trace generation, eval separation, balanced data selection, bf16 DPO,
and isolated/max 9B build recipes, follow [TRAINING.md](TRAINING.md).

| Step | Script |
| --- | --- |
| Inspect LoRA targets and the loss mask | `inspect_model.py`, `chat_data.py` (dry run) |
| Train | `train_qlora.py` |
| Merge (shard-wise) | `../serving/merge_adapter.py` |
| Check the merge against PEFT | `verify_merge.py` |
| Gate on thinking length | `gate.py` (tests: `tests/test_gate.py`) |
| End-to-end smoke on one GB10 node | `jobs/smoke_swift.sbatch` (data: `make_smoke_data.py`, client: `smoke_client.py`) |

## Training data format

Training data is JSONL, one conversation per line:

```json
{"id": "q-0042-high",
 "level": "high",
 "messages": [
   {"role": "system", "content": "You are co_TA, ..."},
   {"role": "user", "content": "<retrieved lab-manual context> ... question"},
   {"role": "assistant", "content": "the answer the student sees",
    "reasoning_content": "the thinking, without <think> tags"}],
 "chat_template_kwargs": {"enable_thinking": true}}
```

- `messages` are rendered with the model's own chat template (`apply_chat_template`), exactly as vLLM renders them. The template must have a generation prompt. Tool calls and `tool` messages work if the template supports them.
- `reasoning_content` is optional; vLLM's newer `reasoning` key works too. An empty or missing value makes a thinking-off turn. Inline `<think>…</think>` at the start of `content` also works, because the template splits it out.
- `chat_template_kwargs` is optional and is passed to the template. If it does not set `enable_thinking`, each assistant turn uses thinking on when it has reasoning and thinking off otherwise.
- `level` and `id` are informational only. They are counted in the data stats.
- Loss goes only on what the model generates. For each assistant turn, that is the text after the generation prompt the server would send, up to and including `<|im_end|>`. For Swift-1.5:
  - Thinking on: the prompt ends `<|im_start|>assistant\n<think>\n`, and the model learns `{reasoning}\n</think>\n\n{answer}<|im_end|>`.
  - Thinking off: the prompt ends `<|im_start|>assistant\n<think>\n\n</think>\n\n`, and the model learns `{answer}<|im_end|>`.
- The prompt and target pieces are tokenized separately, as at inference.
- Every assistant turn is trained (`--train-on last` keeps only the last one). If the template rewrites earlier turns once a later turn exists, only the last turn is trained.
- Examples longer than `--max-seq-len` are dropped by default (`--overlong truncate` cuts them instead).

Check a data file without a GPU:

```
HF_HUB_OFFLINE=1 ./ctr python quant_qlora/qlora/chat_data.py --model ukisai/Swift-1.5-Ornith-9B --data <file> --show 2
```

## LoRA targets (Qwen3.5)

`inspect_model.py` on Ornith-9B shows 32 layers: 24 Gated DeltaNet (`linear_attn`) layers and 8 full-attention (`self_attn`) layers, every 4th. LoRA goes on:

- `self_attn.{q,k,v,o}_proj`
- `linear_attn.{in_proj_qkv, in_proj_z, out_proj}`
- `mlp.{gate,up,down}_proj`

That is 200 modules, or 40.1 M parameters at r16, on the 9B.

Left out:

- `linear_attn.in_proj_a` and `in_proj_b` (hidden → 32 heads): they set the recurrence's decay and write strength, and rank 16 would be half their width.
- `conv1d`, `A_log`, `dt_bias` and the norms, which are not Linear layers.
- The vision tower.
- `mtp.*`, which transformers does not load.

The regex is `common.TARGET_MODULES_REGEX`, and `--target-modules` overrides it.

## Train

```
./ctr python quant_qlora/qlora/train_qlora.py --model ukisai/Swift-1.5-Ornith-9B \
    --train <train.jsonl> [--heldout <heldout.jsonl>] --out /scratch/rowdy/gopal21/gb10_sweep/adapters/<name>
# 9B-lora64: LoRA on the unquantized bf16 weights at rank 64
    ... --base-mode bf16 --rank 64 --alpha 128
```

Defaults match the Gemma 4 31B run:

- r 16, alpha 32, dropout 0.05
- lr 1e-4, linear warmup over 5% of steps, then cosine decay to 10%
- 2 epochs, 8 examples per optimizer step, paged AdamW 8-bit
- `--max-seq-len 4096`

Each step's 8 examples are packed, longest first, into micro-batches of at most `--micro-tokens` padded tokens (default: the max sequence length). The loss is the token mean over the whole step.

The LM-head cross-entropy runs only at supervised positions, in checkpointed chunks. This matters because a 248k-entry vocabulary would otherwise make about 4 GB of logits per 4k tokens.

Outputs:

- `<out>/adapter/`
- `<out>/train_log.jsonl`
- `<out>/train_metrics.json`, which records data stats, tok/s, peak memory and library versions.

### Gated DeltaNet kernels (speed)

The serving venv has no `flash-linear-attention`, so transformers would run the linear-attention layers on its pure-torch reference path. A `--no-deps` install next to the venv gives the Triton kernels. Install it once, on the login node:

```
HF_HUB_OFFLINE=0 ./ctr uv pip install --python .venv/bin/python --target .venv-qlora-fla --no-deps flash-linear-attention fla-core
```

To use it, add it to the path:

```
APPTAINERENV_PYTHONPATH=$PWD/.venv-qlora-fla ./ctr python ... train_qlora.py ...
```

`train_metrics.json` → `env.fla` shows which path ran. In smoke job 829 (Ornith-9B NF4, mean 1182 tokens per example, max 3395):

| Path | Training speed | Step-1 loss |
| --- | --- | --- |
| fla 0.5.2 | 314 tok/s | 1.5209 |
| Torch reference | 204 tok/s | 1.5201 |

Peak memory was the same on both paths.

## Merge

```
./ctr python quant_qlora/serving/merge_adapter.py --base ukisai/Swift-1.5-Ornith-9B \
    --adapter <out>/adapter --out /scratch/rowdy/gopal21/gb10_sweep/ckpts/<ckpt_key> [--notes "..."]
./ctr python quant_qlora/qlora/verify_merge.py --base ukisai/Swift-1.5-Ornith-9B \
    --adapter <out>/adapter --merged /scratch/rowdy/gopal21/gb10_sweep/ckpts/<ckpt_key>
```

For each shard, the merge computes `W + scale·B@A` in fp32 and rounds to bf16. The scale is alpha/r, or alpha/√r with rsLoRA, and it honours `alpha_pattern`; r is read from A. All other tensors are copied unchanged, including `mtp.*` and the vision tower, and untouched shards are copied byte for byte.

The merge refuses DoRA, LoRA biases and `modules_to_save`. It writes:

- `sweep_meta.json` (CONTRACTS) and `merge_info.json`
- the index
- config, tokenizer, chat template, generation and processor configs, and the licence files

It runs on the CPU, needs about one shard of RAM, and takes under a minute for the 9B. It also drops the page cache of the files it writes, because on GB10 that cache counts against vLLM's free-memory check.

`verify_merge.py` loads the base with transformers on the CPU (about 2× bf16 RAM, so use the login node), merges with PEFT's `merge_and_unload`, and compares:

- every targeted weight, which must be within 1 bf16 ulp
- every other loaded tensor, which must be bit-identical
- the raw bytes of every `mtp.*` tensor against the source

It writes `<ckpt>/verify_merge.json` and exits 1 on any failure. `--make-random-adapter DIR` mints a non-zero adapter for testing.

## Gate

```
python quant_qlora/qlora/gate.py <tuned pilot run dir(s)> <untuned pilot run dir(s)> [--tol 0.2] [--json out.json]
```

At every reasoning level, mean `reasoning_tokens` must be within ±20% of the untuned model's.
Both sides must contain all four levels and the same 30 distinct questions at every level.
Any request error in the selected kind fails the gate. Other kinds are ignored.
Use `--kind gate` for the sweep's four-level gate runs; `pilot` remains the CLI default for older runs.

Each argument can be:

- a run dir with `records.jsonl`
- a parent dir, searched recursively (for example the four per-level config-id dirs under `results/runs/`)
- a comma-separated list of either

Each side must hold exactly one checkpoint. Thinking-off must stay at zero when the untuned
model has zero reasoning tokens. `--floor N` explicitly enables the legacy denominator floor;
the sweep uses the strict default of zero. The sweep pipeline also gates MTP acceptance.

The gate prints a table. It exits 0 on pass, 1 on fail and 2 on bad input. Tests: `python quant_qlora/qlora/tests/test_gate.py`.

## Smoke

```
sbatch quant_qlora/qlora/jobs/smoke_swift.sbatch                                   # train + merge + serve
sbatch -t 00:40:00 --export=ALL,STAGES=serve,COMPARE_BASE=1 quant_qlora/qlora/jobs/smoke_swift.sbatch
```

The smoke job:

- trains on `data/smoke_swift.jsonl`, 48 answer-only examples from `data/train.jsonl` with filler thinking blocks at four lengths. This tests the pipeline only; it is not training data.
- merges into `ckpts/ornith9b-bf16-qlora-smoke`
- serves the result with vLLM and `--speculative-config '{"method":"mtp","num_speculative_tokens":1}'`
- sends 6 chat requests and reports MTP acceptance from `/metrics`

Logs go to `logs/ql-smoke-<job>.log` and `logs/smoke-<job>/`.

## Measured on GB10 (Ornith-9B, smoke jobs 829 / 834 / 840 / 844)

| | Setting | Result |
| --- | --- | --- |
| QLoRA training | NF4, r16, fla, examples of 1182 tokens on average (max 3395), 4096-token micro-batches | 314 tok/s. Peak CUDA allocated 14.5 GB (reserved 15.9 GB). NF4 model 7.2 GB, load 17 s. |
| Same, torch Gated DeltaNet path | | 204 tok/s, same peak memory |
| LoRA training | `--base-mode bf16 --rank 64 --alpha 128`, fla | 374 tok/s. Peak allocated 25.5 GB (reserved 26.8 GB). 160 M trainable parameters. |
| Merge | 4 shards on the CPU | 46 s on a node (20 s on the login node), peak RSS 12.0 GB |
| Merge vs PEFT | trained r16 adapter, and a random r64 rsLoRA adapter | 200/200 targeted weights bit-identical. 560 other tensors identical. 15/15 `mtp.*` byte-identical. |
| vLLM 0.30, MTP k=1, 6 requests | merged smoke checkpoint | Loads as Qwen3_5MTP (ready in 192 s) and answers. Draft acceptance 77.8% (1475/1896). |
| Same | untouched base | Draft acceptance 79.9% (1693/2119) |

Under the training defaults, 3 M training tokens would take about 2.7 h on one node for the 9B and about 8 h for the 27B (estimated at ~100 tok/s).

`ckpts/ornith9b-bf16-qlora-smoke` is a pipeline test (12 steps on filler thinking), not for evals.
