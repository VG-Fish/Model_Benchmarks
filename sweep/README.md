# GB10 sweep

Run commands from `Model_Benchmarks`. The source specification is [GB10 Sweep Plan.md](../GB10%20Sweep%20Plan.md).
The checked-in 24 questions are placeholders, suitable for checking the software. The real evals
and a separate training-question set have not been supplied; no production scores or trained
push checkpoints are claimed here.

## What is implemented

- Registry for the 144 core configurations, per-model reasoning controls and fixed pilot budgets.
- Streaming evals, warm-up outside the eval set, grading after timing, optional fixed external
  judge, strict MTP agreement and selection by p90 full-answer time at eight students.
- Closed-loop capacity ramps, binary search after failure, saturation detection, deadline-safe
  artifacts, KV/preemption/MTP monitoring, fixed-rate arrivals and 2k/8k context experiments.
- MCP calculator/SymPy tools, shared question-level thinking budgets, the high-only 8k cap, and
  best-of-three majority voting. Voting uses answers alone; ties choose the first sample.
- Graded natural-trace collection, decontamination, distillation data, bf16 rank-64 LoRA,
  preference pairs/DPO, shard-wise merge and ModelOpt NVFP4/QAD workflows. See
  [training workflows](../quant_qlora/qlora/TRAINING.md) and [NVFP4](../quant_qlora/nvfp4/README.md).
- Accuracy/latency, capacity, memory and Ornith charts, paired-bootstrap accuracy comparisons,
  Pareto layers and configurable top-k labels.

New orchestration and QAD code has local regression coverage. CUDA training, ModelOpt export,
and the complete matrix still require GB10 smoke/eval runs. Earlier GPU observations are recorded
in `phase0/` and the quantization/QLoRA READMEs; they are not substitutes for final evals.

## Staged execution

`pipeline` prints a JSON manifest by default, including command arrays, environment variables,
and blocked prerequisites. `--execute` submits the manifest on Rowdy through the queue guard,
one job at a time, and waits for every job. It does not submit jobs from a preview.

```bash
# Inspect all 36 launches / 144 configurations without submitting anything.
./ctr python -m sweep.pipeline agreement --eval-file evals/course.jsonl

# Calibrate Ornith and the reference model once, from their untuned checkpoints.
./ctr python -m sweep.pipeline pilot --eval-file evals/course.jsonl --execute

# Train/merge/quantize checkpoints separately, then collect gate records at all four levels.
# Each tuned checkpoint needs the corresponding untuned model's gate runs as its baseline.
./ctr python -m sweep.pipeline gate --eval-file evals/course.jsonl --execute

# Every depth gets an agreement check and a stress ramp in its own server launch.
./ctr python -m sweep.pipeline agreement --eval-file evals/course.jsonl --execute

# Full evals only for MTP 0 and the fastest agreeing depth at each reasoning level.
./ctr python -m sweep.pipeline eval --eval-file evals/course.jsonl --execute

# Compute all frontiers, then draw top-k configurations on each chart.
./ctr python -m sweep.frontier --results results --latency-target 30
./ctr python -m sweep.charts --results results --top-k 15 --latency-target 30

# Rerun latency-frontier picks with three card-sampling seeds, plus supplemental ramps.
./ctr python -m sweep.pipeline confirm --eval-file evals/course.jsonl --execute
```

Repeat `--ckpt KEY` to run a subset. Missing checkpoints block execution. Use the same
`--latency-target`, eval file, budgets and judge for all compared runs. `--job-time HH:MM:SS`
sets each allocation's limit; a deadline produces an incomplete artifact, never a valid frontier
point. `--questions-per-student N` controls measured work per student per stress step.
The default 30-second target is provisional and configurable.

Pilot runs use high reasoning only and never replace existing budgets unless explicitly forced.
Gate runs use the first 30 questions at every level, require the same question IDs with no errors,
and compare thinking length within 20%. The CLI gate requires 30 questions, so the 24-question
placeholder cannot certify a trained checkpoint. Missing budgets or failed gates block the sweep.
Depth-1 acceptance must be measurable at every gate level; a drop greater than ten percentage
points requires an MTP refresh before the checkpoint can continue.

The conditional MTP refresh trainer is still unimplemented: it needs a verified differentiable
draft forward and captures of the tuned target's own hidden states. The
[refresh gate and artifact contract](../quant_qlora/mtp/README.md) make that boundary explicit;
the sweep stops if refresh becomes necessary. Training extra draft heads remains a stretch goal.

The prior probes observed different greedy outputs across MTP depths and across repeated
batched runs. The exact-match rule remains strict: disagreeing depths stay in diagnostic outputs
and cannot be selected or ranked. Scores never replace this decoding gate.

Enable the same external judge throughout the sweep with
`--judge MODEL --judge-base-url URL`. The grader refuses self-judging and mixed judging
protocols. Judge requests occur after measured generation. Keep any judge service separate from
the model under test so it does not compete for the same GPU during measurements.

## Serving options and manual workloads

Serving options apply to Ornith-9B checkpoints. Repeat the agreement/eval stages with
`--ckpt ornith9b-bf16-base --option tools` or `--option cap8k`. Best-of-three has no exact-match
stage: run `pipeline eval --ckpt ornith9b-bf16-base --option bo3`; it uses card sampling at MTP 0.
The 8k option changes the high level only. Tools run through the servers configured in
[`tools/servers.json`](tools/servers.json).

```bash
# Existing running server: capacity at each reasoning level.
./ctr python -m sweep.stress --server-dir results/servers/KEY.mtp0-JOB \
  --questions-per-student 5 --max-students 256 --latency-target 30

# Frontier-pick supplementary checks on that same server.
./ctr python -m sweep.stress --server-dir results/servers/KEY.mtp0-JOB --levels off \
  --arrival open --request-rates .25,.5,1,2 --duration 60
./ctr python -m sweep.stress --server-dir results/servers/KEY.mtp0-JOB --levels off --context-tokens 2048
./ctr python -m sweep.stress --server-dir results/servers/KEY.mtp0-JOB --levels off --context-tokens 8192

# Standalone allocation, with the same four-job / one-feature-job guard.
SWEEP_JOB_PREFIX=st- bash sweep/submit.sh -J st-ornith sweep/stress.sbatch \
  ornith9b-bf16-base 0 off evals/course.jsonl
```

One best-of-three student consumes a request with three output sequences; latency ends after all
three finish and throughput includes all three. Tool time and every tool round count toward a
student's full-answer latency. Supplemental workloads write `results/stress_extra/`, so they
cannot replace the closed-loop capacity measurement in `results/stress/`. Context experiments
preserve the question/retrieval, pad the chat prompt to the target, and reject prompts already
longer than it. Missing preemption counters make a step fail rather than imply zero preemptions.

## Local validation

Validated on 2026-10-16: **484 tests passed**, Python compilation and batch-script syntax
checks passed, and all four charts rendered from synthetic data. The charts were checked
visually; synthetic values are not benchmark results.

Additional behavior tests exercise the real submission shell scripts, DPO data-preflight CLI,
safetensors export repair, streaming HTTP responses, MCP calculator recovery, and CPU QAD
optimization. They cover blocked submissions, strict training gates, eval/trace provenance,
missing or malformed grade scoring, natural completions in capacity tests, unchanged MTP bytes,
and shared tool budgets. Scheduler and model responses use local controlled fixtures;
these tests do not establish CUDA kernel correctness or model quality.

The CUDA serving environment stays unchanged. Use a separate test environment on a laptop:

```bash
uv venv /tmp/gb10-tests --python 3.12
uv pip install --python /tmp/gb10-tests/bin/python \
  pytest openai numpy matplotlib sympy mcp torch safetensors
MPLCONFIGDIR=/tmp/gb10-mpl OMP_NUM_THREADS=1 /tmp/gb10-tests/bin/python -m pytest \
  sweep/tests sweep/tools/tests quant_qlora/qlora/tests quant_qlora/nvfp4/tests quant_qlora/mtp/tests -q
```

Tests start temporary localhost HTTP/MCP servers and isolated Python subprocesses. An environment
that prohibits local socket binding needs permission to run those tests. GPU/model imports are
lazy; CPU tests validate selection, losses and workflow behavior without downloading model weights.
