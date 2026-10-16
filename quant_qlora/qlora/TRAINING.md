# Course trace training and Ornith push workflows

Run commands from `Model_Benchmarks/`. These workflows prepare data and train adapters;
they do not claim that a full course run, preference tuning or QAD has already succeeded.
Use real course prompts and retrieved manual context. The existing fabricated-fact demo
and smoke fixtures are not the sweep training corpus.

## Separate training questions from held-out questions

Create `train-items.jsonl` in the [eval item schema](../../evals/README.md), with a fixed
system prompt, context in the user messages, and a grading block for each question.
Include every held-out eval, pilot and warmup set through repeated `--eval` arguments.
When context is long, add an `overlap_text` string containing only the question to both
training and held-out items. This avoids comparing mostly shared manual excerpts.

Data preparation runs independently from the GPU environment. Install
`sentence-transformers` in a dedicated data venv; it uses a CPU sentence encoder by
default (`sentence-transformers/all-MiniLM-L6-v2`, first use downloads model weights).
Every collection/selection/pair command refuses shared IDs, exact/fuzzy matches and
embedding-near held-out questions before producing training data. Similarity screening
is a conservative aid, not proof that every semantic paraphrase was detected; review
the proposed corpus and rejected pairs. `--lexical-only` explicitly omits embeddings
and is appropriate only after a separate manual paraphrase review. Each output has a
manifest recording the held-out hashes and screening mode.

## Generate self traces, then select correct natural completions

Start the untuned model with vLLM's reasoning parser, at MTP 0. Generate on a training
node after pilot calibration has produced `results/budgets.json`. With a running
Ornith server named `ornith9b-bf16-base`:

```sh
python -m quant_qlora.qlora.traces collect \
  --items train-items.jsonl --eval evals/course.jsonl --eval evals/warmup.jsonl \
  --model ornith9b --served-model ornith9b-bf16-base --url http://127.0.0.1:8000/v1 \
  --budgets results/budgets.json --samples 4 --out data/raw_ornith9b.jsonl
python -m quant_qlora.qlora.traces select \
  --items train-items.jsonl --eval evals/course.jsonl --eval evals/warmup.jsonl \
  --samples data/raw_ornith9b.jsonl --out data/self_ornith9b.jsonl
```

Run the same commands with `--model swift27b`, its served name and separate raw output
to create `data/self_swift27b.jsonl` for core 27B QLoRA. Select those same teacher samples
into `data/teacher_swift27b.jsonl` for the 9B distillation ablation. Each collected request
uses the shared sweep controls for off/low/medium/high, model-card sampling and a saved
seed. `--samples` means samples **at each of the four levels**. Rerunning an identical
collection resumes it; changed inputs/settings require a new output path.

Selection regrades answers through `sweep.grade`. For questions requiring the optional
external judge, add `--judge MODEL --judge-url URL` consistently to selection and
preference commands. The shared identity check refuses any sweep model as the judge.
Judge failures remain ungraded and cannot become either winner or loser training data.

Only `finish_reason=stop`, error-free traces with authoritative server token counts and
no budget/cap hit qualify. Missing counts fail closed: check the serving parser/usage
fields if every thinking trace is rejected. Thinking-on traces need actual reasoning;
thinking-off traces must contain none. Selection keeps the shortest **total completion**
per question/level, then downsamples to an equal number at all four levels. It fails
if any level has no correct natural trace. Inspect the manifest before training.

## Core QLoRA, distillation and rank 64

```sh
./ctr python quant_qlora/qlora/chat_data.py --model ukisai/Swift-1.5-Ornith-9B \
  --data data/self_ornith9b.jsonl --max-seq-len 8192
./ctr python quant_qlora/qlora/train_qlora.py --model ukisai/Swift-1.5-Ornith-9B \
  --train data/self_ornith9b.jsonl --out /scratch/rowdy/gopal21/gb10_sweep/adapters/ornith9b-qlora \
  --max-seq-len 8192 --overlong drop
```

The core settings remain NF4, rank 16, alpha 32, learning rate 1e-4, two epochs,
effective batch 8. `9B-distil` changes only the data to `teacher_swift27b.jsonl`.
`9B-lora64` uses self data with `--base-mode bf16 --rank 64 --alpha 128`.
Check the rendered length distribution and retained level counts; increase sequence
length rather than cutting a trace. Use `--overlong drop` for sweep training.

## Preference tuning on the merged bf16 checkpoint

Collect at least four samples per question/level **from the merged core QLoRA policy**,
using the same `traces collect` command with that checkpoint's served name. Stop the
generation server before training so the GPU memory is available.

```sh
python -m quant_qlora.qlora.preference \
  --items train-items.jsonl --eval evals/course.jsonl --samples data/raw_core_policy.jsonl \
  --out data/core_pairs.jsonl
./ctr python -m quant_qlora.qlora.train_dpo \
  --items train-items.jsonl --eval evals/course.jsonl --pairs data/core_pairs.jsonl \
  --model /scratch/rowdy/gopal21/gb10_sweep/ckpts/ornith9b-bf16-qlora \
  --out /scratch/rowdy/gopal21/gb10_sweep/adapters/ornith9b-pref \
  --max-seq-len 8192 --preflight-data-only
```

Repeat with `--preflight` to inspect tokenization, then remove that flag to train.
The data venv performs semantic screening; install the same dependency in the training
venv for its repeat check, or use `--lexical-only` there after reviewing the screened
corpus and matching its saved hashes. Repeat every held-out file on every command.

A pair always has one question, level and template control. The chosen completion is
the shortest correct sample. A graded incorrect sample is preferred as the rejection;
otherwise the longest correct sample is usable when it is at least 20% longer. Cut,
failed and ungraded samples are excluded from both sides. Pairs are balanced across
levels, revalidated before training, and rebalanced after whole overlong pairs are
dropped. The trainer uses sequence log probabilities on assistant tokens, including
reasoning, with standard DPO reference subtraction. A frozen bf16 base with adapters
disabled serves as the reference, so a second model copy is unnecessary. Defaults are
rank 16, beta 0.1, learning rate 5e-6, one epoch and effective batch 8. Output uses the
same `adapter/`, `train_log.jsonl`, `train_metrics.json` contract as SFT.

## Build and gate isolated/max checkpoints

Print argument arrays for an isolated ablation with `core`, `distil`, `lora64`, `pref`
or `qad`. After measuring which options helped, make a max recipe explicitly:

```sh
python -m quant_qlora.push.plan max --format nvfp4 \
  --keep distil --keep lora64 --keep pref --keep qad \
  --items train-items.jsonl --eval evals/course.jsonl --calib calib.jsonl \
  --data-root /scratch/rowdy/gopal21/gb10_sweep/data > max-plan.json
```

The planner executes nothing. Its commands train on the selected data, merge shard by
shard, resample preferences from the max SFT policy, train DPO, and quantize if selected.
Use the measured best format. QAD is rejected for bf16. NVFP4 stages use an isolated
ModelOpt venv and save/restore the **exact** preceding PTQ state; an isolated core QAD
ablation requires the core build's `ornith9b-qlora.pth` and matching JSON provenance.
See [NVFP4 instructions](../nvfp4/README.md) for conditional architecture, memory,
kernel/export and bf16 comparison checks.

The four-level gate requires at least 30 identical pilot IDs on each side, finite
counts, no failed requests and thinking lengths within 20% of untuned. Zero thinking
at off must remain zero. `python -m sweep.pipeline gate --execute` also measures MTP
depth-1 acceptance; a drop greater than 10 percentage points blocks evaluation until
refresh and recheck. An MTP trainer must expose the real draft layer and validate its
logits against serving; Transformers' Qwen3.5 loader currently ignores `mtp.*`, so the
SFT/DPO trainer cannot refresh it. [Transformers source](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py)
and [vLLM draft implementation](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_5_mtp.py)
define that boundary. See `quant_qlora/mtp/` for the conditional refresh contract.

After a gate passes, execute agreement then eval through `sweep.pipeline` as described
in [sweep/README.md](../../sweep/README.md). Keep the base budgets for every tuned
checkpoint. Actual GB10 SFT, DPO, ModelOpt/QAD export and MTP parity remain runtime
validation steps; the CPU tests cover filtering, templates, gradients and tiny merges.
