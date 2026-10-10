# Deployment note: Gemma 4 31B QAT W4A16 on vLLM (for the Task 2 vLLM and Task 3 TensorRT-LLM owners)

Measured on one GB10 node (c000) of rowdy with vLLM 0.30.0 in the team container (`./ctr`). Full numbers are in
`results/summary.md`. **[verified]** means it was run here; **[unverified]** means it was only reasoned or read about.

## 1. Command for the quantized model [verified, Slurm job 684]

```bash
cd ~/AI_ECE_Tutor/Model_Benchmarks
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True          # GB10 workaround A
./ctr vllm serve google/gemma-4-31B-it-qat-w4a16-ct \
  --served-model-name co_ta \
  --max-model-len 8192 \
  --language-model-only \
  --safetensors-load-strategy eager \
  --kv-cache-memory-bytes 16G \
  --gpu-memory-utilization 0.80 \
  --default-chat-template-kwargs '{"enable_thinking": false}'
```

- `--safetensors-load-strategy eager` is GB10 workaround B, and `--gpu-memory-utilization 0.80` is GB10 workaround D (section 3).
- `--language-model-only` sets every multimodal limit to 0, so vLLM never builds or loads the vision tower.
- `--default-chat-template-kwargs '{"enable_thinking": false}'` disables thinking. With it, the template ends the prompt with an empty `<|channel>thought\n<channel|>` block.
- The benchmark also passed `--no-enable-prefix-caching --seed 0 --host 127.0.0.1 --port <p>`. Leave prefix caching **on** in production, because every co_TA request shares the system prompt.
- Health check: `GET /health`. The API is OpenAI-compatible at `/v1/chat/completions`.

## 2. What changes compared with the bf16 baseline

- **Only the model path changes.** No `--quantization` flag is needed. vLLM reads `quantization_config` from `config.json`, which declares compressed-tensors, `pack-quantized`, symmetric INT4 weights, group size 32, activations left at 16-bit. On sm_121 it selects `MarlinLinearKernel` for `CompressedTensorsWNA16` [verified, from the log].
- **What stays bf16:** the embeddings and the tied `lm_head`, the vision tower (it is in the checkpoint's ignore list and is skipped anyway), all activations, and the KV cache (`kv_cache_dtype=auto`).
- **Same tokenizer and template:** the tokenizer, `chat_template.jinja` and generation config are byte-identical to the baseline. Prompt token counts are identical too (`results/prompt_render.json`).
- **Weights shrink and the KV cache does not:** weights are 18.4 GiB instead of 57.8 GiB (vLLM `Model loading took`). KV cost per token is identical, 28,845 tokens per 16 GiB (about 580 KiB per token). Only 3.5 full 8k-token requests fit in 16 GiB, so the ~39 GiB of freed memory is best spent on KV cache (roughly 70k more tokens) or on co-hosting other models. On this node the bf16 model leaves about 50 GiB for everything else; W4A16 leaves about 90 GiB.
- **Speed:** decode is memory-bandwidth bound on GB10. Measured single-stream decode is 11.7 tok/s for W4A16 against the bf16 figure in `results/summary.md`. TTFT for a ~2k-token prompt is about 2.7 s for W4A16.
- **Startup:** about 4 min cold either way. torch.compile and CUDA-graph capture dominate, and the W4A16 checkpoint reads in 33 s instead of 87 s.

## 3. GB10 workarounds both variants need on rowdy

Environment: driver 595.58.03, kernel 7.0.11, `uvm_ats_mode=1`, CUDA 13.0 container. The QLoRA agent root-caused A and B independently: `quant_qlora/qlora/common.py`, `diag_alloc.py`, `diag_copy.py`.

**A. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` [verified]**
- Problem: a single default-allocator CUDA block of 4 GiB or more faults with `CUDA error: unspecified launch failure` or `illegal memory access`.
- Seen here: gemma-4-E2B-it, which has a 4.7 GB per-layer embedding table, failed to load in job 654. It loaded with this variable set in job 681.
- Who needs it: vLLM's 16 GiB KV cache and any large weight are affected. Pageable host-to-device copies above 4 GiB failed in our own size sweep, while copies just under 4 GiB worked.

**B. `--safetensors-load-strategy eager` [verified]**
- Problem: the default strategy (mmap plus vLLM's automatic NFS prefetch) hung inside libcuda on the first host-to-device copy out of the mmap, with the GPU idle. Job 667 sat at `Loading safetensors checkpoint shards: 0%` for 75 min even though the prefetch had finished in 23 s.
- With the fix: eager reads each shard into anonymous memory first, and the W4A16 weights then load in 38 s.
- Scope: the HF cache is on NFS. We did not test local disk because the GB10 `/tmp` has only 9 GB free.

**C. Keep shards at or below ~4 GiB when using eager [verified]**
- Problem: eager holds a whole shard in CPU RAM (in the W4A16 run, process RSS peaked at 39.5 GiB for its 21.7 GiB file). vLLM has already allocated all GPU weights by then, and on GB10 both come from the same ~124 GiB pool.
- Impact: the bf16 checkpoint's first shard is 46.4 GiB, so loading it would need about 58 + 46+ GiB plus overhead, too close to the limit.
- What we did: we resharded it with `quant_compare/reshard.py` into 15 shards of ≤4 GiB at `/home/gopal21/.cache/task4_reshard/gemma-4-31B-it`. Tensor names and bytes are the same, and spot-checked tensors are bit-identical. bf16 startup peaked at 89 GiB of 124. The W4A16 single file works as shipped, with a startup peak footprint of 65 GiB that drops to 47 GiB once serving.

**D. Set `--gpu-memory-utilization` to about 0.85 or less, even with `--kv-cache-memory-bytes` [verified]**
- Problem: vLLM 0.30 still refuses to start if free memory is below `util × 123.76 GiB`. The default of 0.92 failed in job 665 with 113.16 GiB free.
- Advice: the OS, page cache and other jobs share this pool. Pin the KV size explicitly with `--kv-cache-memory-bytes` and treat `--gpu-memory-utilization` as a sanity bound.

**E. Informational [verified]**
- Gemma 4 mixes head dimensions (256 for sliding-window layers, 512 for global layers), so vLLM forces the `TRITON_ATTN` backend because FA4 is unavailable.
- `nvidia-smi` reports device memory as `[N/A]`, but `nvidia-smi --query-compute-apps=pid,used_memory` works per process.
- `cudaMemGetInfo` on GB10 counts page cache as used, so use `/proc/meminfo` MemAvailable for node headroom.

## 4. TensorRT-LLM [unverified: TensorRT-LLM is not installed in this container; Task 3 should confirm on their build]

- **The checkpoint format is probably not loadable by TRT-LLM as-is.** It is llm-compressor's compressed-tensors `pack-quantized` INT4 (group 32, symmetric, int32-packed `weight_packed`/`weight_scale`/`weight_shape`). As far as I know, TRT-LLM's quantized-checkpoint paths target NVIDIA ModelOpt exports (`hf_quant_config.json`: FP8, NVFP4, INT4-AWQ, W4A8-AWQ) and its own conversion scripts. I am not aware of a loader for compressed-tensors INT4 pack-quantized, so assume TRT-LLM needs its own checkpoint.
- **Check model support first.** Gemma 4 is a new architecture: heterogeneous head dims, K=V global attention (`attention_k_eq_v`), proportional RoPE, and 1024-token sliding windows.
- **Likely path:** quantize with ModelOpt starting from Google's bf16 QAT release, `google/gemma-4-31B-it-qat-q4_0-unquantized` (not in our cache). Those weights already sit on the Q4_0 grid, so INT4-AWQ / W4A16 with **group size 32** is the closest like-for-like (ModelOpt's AWQ default is 128).
- **Alternatives:** NVFP4 (FP4 weights and activations, native on Blackwell sm_12x) or FP8. Both are faster on paper, but they no longer match the grid the QAT was trained for, so re-run `eval_set.jsonl` and compare against `results/summary.md`.
- **GB10 workarounds still apply.** TRT-LLM on these nodes will face the same allocation and loading issues (A–C), so expect to need the same workarounds.
