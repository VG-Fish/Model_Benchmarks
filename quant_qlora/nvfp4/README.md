# NVFP4 recipe (GB10 Pareto sweep, Phase 1)

One recipe turns any bf16 Qwen3.5-family checkpoint (base, merged QLoRA, push) into an NVFP4 checkpoint
that vLLM 0.30 serves as `modelopt`, with the MTP draft layer intact. Checkpoints land in
`/scratch/rowdy/gopal21/gb10_sweep/ckpts/<ckpt_key>/` with `sweep_meta.json` (see `sweep/CONTRACTS.md`).

| file | what it does | venv |
| --- | --- | --- |
| `make_calib.py` | builds the calibration set from a running bf16 vLLM server | serving `.venv` |
| `quantize.py` | ModelOpt PTQ, export, MTP put back, `sweep_meta.json` | `.venv-modelopt` |
| `check_ckpt.py` | 24-question eval, spec-decode counters, report vs bf16 | serving `.venv` |
| `check_ckpt.sh` | sbatch: serve checkpoint with MTP k=1, eval, report | |
| `pipeline.sbatch` | sbatch: calib + bf16 reference, then quantize, then check, for one model | |
| `serve_lib.sh`, `dropcache.py` | vLLM start/stop with the GB10 workarounds; page-cache drop before each start | |
| `fp4_kernel_check.py` | Phase 0 FP4 GEMM microbenchmark | serving `.venv` |
| `modelopt-requirements.txt` | `uv pip freeze` of `.venv-modelopt` | |

## Recipe

ModelOpt 0.47.0, `max` calibration, from bf16 safetensors (never GGUF).

| part | format |
| --- | --- |
| MLP `gate_proj`, `up_proj`, `down_proj` | NVFP4 W4A4: E2M1 weights and activations, 16-element blocks, E4M3 block scales + FP32 tensor scale |
| attention: `self_attn.{q,k,v,o}_proj`, `linear_attn.{in_proj_qkv,in_proj_z,out_proj}` | FP8 E4M3 W8A8, per-tensor static scales |
| `lm_head`, `embed_tokens`, vision tower, MTP layer, `linear_attn.{in_proj_a,in_proj_b,conv1d}`, norms | bf16 (unchanged) |
| KV cache | not quantized (bf16) |

Compared with the reference builds:

| | ours | ukisai Swift-1.5-Qwen3.8-27b-NVFP4 | nvidia Qwen3.6-35B-A3B-NVFP4 |
| --- | --- | --- | --- |
| MLP / experts | NVFP4 W4A4 | NVFP4 W4A4 | NVFP4 W4A16 (weight-only) |
| attention (full + GDN qkv/z/out) | FP8 | FP8 | FP8 |
| lm_head | **bf16** (plan) | NVFP4 | NVFP4 W4A16 |
| embeddings, vision, in_proj_a/b, conv1d | bf16 | bf16 | bf16 |
| MTP | bf16, `ignore: ["mtp*"]` | bf16, `ignore: ["mtp*", "mtp.layers.0*"]` | bf16, same |
| KV cache | bf16 | bf16 | FP8 |
| ModelOpt | 0.47.0 | 0.47.0rc1.dev90 | 0.44.0 |

ModelOpt's own `qwen3_5` recipes (`modelopt_recipes/huggingface/qwen3_5/ptq/`) use the same FP8-attention
split, but with weight-only NVFP4 and an FP8 KV cache. We keep W4A4 so vLLM can choose either the CUTLASS FP4
GEMM or the Marlin weight-only path at serve time; a W4A16 checkpoint can only use Marlin.
`quantize.py --attn nvfp4|bf16` and `--quant-lm-head` exist for experiments; the sweep uses the defaults.
The bf16 lm_head costs memory traffic: about 2 GB read per decode step on both models (vocab 248,320),
about 1.5 GB more than NVFP4.

MTP: transformers drops `mtp.*` on load (`_keys_to_ignore_on_load_unexpected = ["^mtp.*"]`), so
`quantize.py` reads the 15 `mtp.*` tensors from the source shards and passes them to
`export_hf_checkpoint(extra_state_dict=...)`. It then checks that they are bit-identical in the output,
that `mtp*` is in `hf_quant_config.json` `exclude_modules` and `config.json` `quantization_config.ignore`,
and that no source tensor name is missing.

## Calibration set (`make_calib.py`)

There is no real lab-manual corpus in the repo, and loadgen's 8 hand-written excerpts are too few for 512
distinct prompts. So the bf16 model writes one:
1. corpus (`calib/corpus.json`, shared by all models and reused): for 48 ECE lab topics (DMM, scope, RC/RLC,
   diodes, BJTs/MOSFETs, op-amps, 555, logic/K-maps, Verilog FSMs, FPGA flow, GPIO/ISR/ADC/PWM/UART/I2C/SPI,
   motor drivers, sensors, sampling, safety, error analysis) the model writes a lab-handout section and 10
   student messages in a student's voice (concept, check-my-numbers, symptoms, code snippets, "just give me
   the answer"). The first model to run writes it (Ornith-9B); every later model and checkpoint reuses it.
2. 512 prompts (seed 0): 70% RAG-style (co_TA-like system prompt + 1-3 handout sections, the right one plus
   distractors, + a student question), 15% loadgen-style (`loadgen.make_prompt` with its own excerpts and
   questions), 15% bare questions.
3. Responses from the bf16 model being quantized: even-numbered prompts think (temperature 0.6, max 1536
   tokens; Swift-27B cycles `reasoning_effort` low / medium / xhigh), the rest answer with thinking off
   (temperature 0.7, max 768).
4. Each sample is `chat_template(messages, add_generation_prompt=True, enable_thinking=...)` + the
   completion (`reasoning\n</think>\n\n` + answer + `<|im_end|>`), i.e. the token stream the server sees.

Output: `/scratch/rowdy/gopal21/gb10_sweep/calib/<model>/{gen.jsonl,calib.jsonl,calib_meta.json}`.
Calibration feeds one chat per forward pass, truncated at 4,096 tokens.

## Install `.venv-modelopt` (once, on the rowdy login node, inside the container)

```bash
cd ~/AI_ECE_Tutor/Model_Benchmarks
./ctr uv venv .venv-modelopt --python 3.12
HF_HUB_OFFLINE=0 ./ctr uv pip install --python .venv-modelopt/bin/python \
  "torch==2.13.0" "nvidia-modelopt==0.47.0" "transformers>=5.2,<5.15" "accelerate>=1.10" \
  huggingface_hub safetensors datasets sentencepiece tiktoken nltk "peft>=0.17"
# resolved: torch 2.13.0+cu130 (PyPI aarch64 wheel, same as the serving venv), nvidia-modelopt 0.47.0,
# transformers 5.14.1 (ModelOpt's [hf] extra pins <5.15; Qwen3.5 support needs >=5.2). Full list:
# modelopt-requirements.txt. Reproduce exactly with:
#   ./ctr uv pip install --python .venv-modelopt/bin/python -r quant_qlora/nvfp4/modelopt-requirements.txt
```

We skip `nvidia-modelopt[hf]` because it pulls deepspeed and diffusers; the explicit list above covers what the
HF PTQ path imports. The serving `.venv` is not touched. Run the venv with `./ctr .venv-modelopt/bin/python ...`.

## Usage

### QAD after the core quantization

Save the uncompressed ModelOpt PTQ state when building the core tuned NVFP4 checkpoint. QAD
restores that exact state and matches the same merged bf16 teacher; it does not train the packed
deployment tensors or recalibrate a different quantizer. See NVIDIA's
[QAD guide](https://nvidia.github.io/Model-Optimizer/guides/quantization_aware_training_and_distillation.html)
and [state save/restore API](https://nvidia.github.io/Model-Optimizer/guides/2_save_load.html).

```bash
./ctr .venv-modelopt/bin/python quant_qlora/nvfp4/quantize.py \
  --src /scratch/rowdy/gopal21/gb10_sweep/ckpts/ornith9b-bf16-qlora \
  --key ornith9b-nvfp4-qlora --calib /scratch/rowdy/gopal21/gb10_sweep/calib/ornith9b/calib.jsonl \
  --save-ptq /scratch/rowdy/gopal21/gb10_sweep/ptq/ornith9b-qlora.pth

./ctr .venv-modelopt/bin/python quant_qlora/nvfp4/quantize.py \
  --src /scratch/rowdy/gopal21/gb10_sweep/ckpts/ornith9b-bf16-qlora \
  --key ornith9b-nvfp4-qad --calib /scratch/rowdy/gopal21/gb10_sweep/calib/ornith9b/calib.jsonl \
  --restore-ptq /scratch/rowdy/gopal21/gb10_sweep/ptq/ornith9b-qlora.pth \
  --qad-data /scratch/rowdy/gopal21/gb10_sweep/traces/ornith9b/train.jsonl \
  --qad-eval-file evals/course.jsonl --qad-epochs 1 --qad-max-len 4096
```

Run these inside a GPU allocation. The QAD data environment also needs `sentence-transformers`
and its locally cached encoder for the overlap check. Install it in `.venv-modelopt` or expose
the dedicated data environment's packages; leave the serving venv untouched. Training uses a
frozen bf16 teacher and chunked forward-KL loss on the core training chats. Only enabled
quantized linear weights update; bf16 exclusions, MTP and quantizer scales stay fixed. Whole
overlong chats are dropped. `--qad-max-steps` permits a short smoke test. CPU loss/freeze tests
pass; full Qwen/ModelOpt training/export and peak GB10 memory remain to be measured.

Re-run `check_ckpt.sh` against the merged bf16 reference, then the four-level QLoRA/MTP gates.
Only build `9B-QAD` if the core grid selects NVFP4. A missing source tensor or changed MTP tensor
now aborts export before publishing the checkpoint.

```bash
# whole Phase 1 for one model (calib + bf16 reference answers, quantize, check)
sbatch -J q4-ornith9b -t 01:30:00 quant_qlora/nvfp4/pipeline.sbatch ornith9b
sbatch -J q4-swift27b -t 03:30:00 quant_qlora/nvfp4/pipeline.sbatch swift27b

# a merged QLoRA (or push) checkpoint: same recipe, same calibration set, then the check
./ctr .venv-modelopt/bin/python quant_qlora/nvfp4/quantize.py --src <merged bf16 dir> \
    --key swift27b-nvfp4-qlora --calib /scratch/rowdy/gopal21/gb10_sweep/calib/swift27b/calib.jsonl \
    --source-note "merge of <adapter> onto ukisai/Swift-1.5-Qwen3.8-27b"      # inside a GB10 allocation
sbatch quant_qlora/nvfp4/check_ckpt.sh /scratch/rowdy/gopal21/gb10_sweep/ckpts/swift27b-nvfp4-qlora <merged bf16 dir>
```

`check_ckpt.sh <ckpt> [<bf16 ref>]` serves the checkpoint with `--speculative-config
'{"method":"mtp","num_speculative_tokens":1}'` and answers the 24 questions in `quant_compare/eval_set.jsonl`
(temperature 0, thinking off, max 1,024 tokens, 8 in flight). It writes `results/<key>/check.md|json`: the vLLM
`Selected <kernel> for <method>` lines (FP4 and FP8), MTP draft/accept counts from `/metrics`, pass rates by
`quant_compare/checks.py` next to the bf16 reference (`results/ref/<model>-bf16-<train>.json`, made from
`<bf16 ref>` if missing), and answer agreement (`quant_compare/analyze.similarity`). Gates: FP4 kernel named,
MTP accepted tokens > 0, NVFP4 pass count within 2 of bf16.

GB10 notes: vLLM's startup check counts page cache as used memory, so `vllm_start` drops the cache of the
model files first (`dropcache.py`) and sets `--gpu-memory-utilization` from the real free memory (at most 0.85;
the KV pool is pinned with `--kv-cache-memory-bytes`). `quantize.py` loads with the same NFS-mmap clone patch
as `quant_qlora/qlora/common.py` and writes shards of at most 4 GB.

## Results

State on 2026-10-15 (jobs 827, 830, 835, 846; 827-835 used about 0.8 node-hours):

| Item | Status | Where |
|---|---|---|
| ornith9b calibration set + bf16 reference | done (835) | `calib/ornith9b/calib.jsonl`, `results/ref/ornith9b-bf16-base.json` |
| ornith9b smoke checkpoint | done (835), checked, then deleted | `results/ornith9b-nvfp4-smoke/check.md` |
| `ornith9b-nvfp4-base` | job 846 failed; rerun not in the repo yet | `logs/q4-ornith9b-846.out` |
| `swift27b-nvfp4-base` | not yet run | |
| QLoRA / push NVFP4 checkpoints | not yet run | |
| `fp4_kernel_check.py` timing | run 2026-10-14; output not saved in the repo | numbers quoted in `.agent_notes/PLAN.md` |

Jobs:

| Job | Key | Node | Result |
|---|---|---|---|
| 827 | ornith9b-nvfp4-smoke | | failed: incomplete `snapshot_download`; fixed in `resolve_src` |
| 830 | ornith9b-nvfp4-smoke | | quantize OK; vLLM refused to start (free 94.8 < 0.85 x 123.76 GiB, page cache counted as used); fixed with `dropcache.py` |
| 835 | ornith9b-nvfp4-smoke | c002 | done in 43 min (calib, ref, quant, check) |
| 846 | ornith9b-nvfp4-base | c002 | calib + ref existed, skipped; failed at vLLM start with a 2 GiB `dropcache.py` margin (now 6 GiB, `DROPCACHE_MARGIN_GIB`) |

Details:

- Calibration set for ornith9b is built: `calib/ornith9b/calib.jsonl` has 512 chats (360 RAG, 73 loadgen,
  79 bare) and 1.55 M tokens (mean 3,024, max 5,953). 256 of them think; 176 of those traces were cut at 1,536
  tokens. The shared `calib/corpus.json` (48 sections, 480 questions) was written by Ornith-9B. Generation
  ran at 365 tok/s, taking 21 min of the 30-min calib stage.
- bf16 reference for ornith9b: `results/ref/ornith9b-bf16-base.json`, 21/24 pass.
- Smoke checkpoint (deleted after the check): the 9B quantized on 16 prompt-only samples
  (`results/ornith9b-nvfp4-smoke/check.md`). Quantize + export + MTP copy took 60 s with a peak node memory of
  39 GiB; the checkpoint is 9.6 GiB. vLLM loaded it as `modelopt` MIXED_PRECISION and logged
  `Using FlashInferCutlassNvFp4LinearKernel for NVFP4 GEMM`, plus `FlashInferFP8ScaledMMLinearKernel` for
  attention. MTP k=1 accepted 75.3% of draft tokens (mean acceptance length 1.75). It passed 19/24 vs 21/24 for
  bf16, with the same verdict on 22/24 (flips: `numeric_06_555_astable`, `code_05_verilog_blocking_shift`).
  Answers are paraphrases (word similarity 0.24) and run about 14% longer. Decode at concurrency 8 was
  36.5 tok/s per request vs 14.0 for bf16. Serving peak node memory was 48.8 GiB.
- `ornith9b-nvfp4-base`: job 846 started 21:27 on c002 and skipped the calib stage. The synced log ends
  after the bf16 model loaded (13.5 s; node peak 32.7 GiB at 32.6 s), so the quantize numbers are not in the
  repo. Per `sweep/CONTRACTS.md` it then failed at vLLM's startup memory check with the old 2 GiB margin. Rerun
  with the first `pipeline.sbatch` command above; whether the quantize stage skips depends on the checkpoint
  on /scratch.
- `swift27b-nvfp4-base`: not yet run. It runs all three stages, about 2-2.5 h. At 365 tok/s for the 9B, trace
  generation for the 27B should take about 1 h; use `-t 03:30:00` (as above) or `CALIB_CONC=128`.
- First vLLM start of an NVFP4 checkpoint on a node can wait on FlashInfer's JIT lock in the shared NFS
  `~/.cache/flashinfer` while another job builds the SM121 FP4/FP8 GEMMs (job 835 waited ~9 min). The
  `.so` files are now cached (`0.6.18.post1/121a/cached_ops/{fp4_gemm_cutlass_sm120,gemm_sm120}`).
