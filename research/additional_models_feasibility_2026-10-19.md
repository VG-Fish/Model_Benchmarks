# Additional model feasibility for the GB10 ECE 2k7 benchmark

Researched 2026-10-19, America/Indiana/Indianapolis. Public primary sources only; no checkpoints downloaded, remote files changed, or GPU jobs submitted. This is a shortlist for testing, not measured ECE performance.

Start the architecture-diversity comparisons with **GPT-OSS 20B MXFP4** and **Llama 3.3 70B NVFP4**. Follow with **GPT-OSS 120B MXFP4** if the smaller model's serving implementation is correct. **Mistral Small 4 NVFP4** is an interesting larger MoE candidate, with more single-GB10 integration uncertainty. DeepSeek R1 Distill 32B is a useful historical reasoning control at lower priority. None of these five candidates appears in the completed [tested inventory](../results/ece2k7-20261018/tested_inventory.json).

## Serving budget and compatibility

The local [contracts](../sweep/CONTRACTS.md) pin vLLM 0.30.0 and Transformers 5.17.0. Existing experiments used one ARM64 GB10, approximately 124 GiB unified memory, 32 GiB KV allocation, 16,384 maximum model length, eight students, and prefix caching off. The [completed results](../results/ece2k7-20261018/BENCHMARK_SUMMARY.md) show that serving memory can substantially exceed checkpoint size.

For screening below, `remaining = 124 GiB - checkpoint GiB - 32 GiB KV`. This is **arithmetic headroom**, not measured free memory: the OS, idle processes, activations, temporary loading/repacking, CUDA workspaces and allocator overhead must fit within it. GB uses decimal bytes; GiB uses 2^30 bytes. Rounded file sizes are marked approximate. A 16k per-request limit does not mean a fixed KV pool can hold eight fully occupied 16k requests for every architecture.

NVIDIA's current [DGX Spark vLLM playbook](https://github.com/NVIDIA/dgx-spark-playbooks/blob/main/nvidia/vllm/README.md) explicitly lists GPT-OSS 20B/120B MXFP4 and Llama 3.3 70B NVFP4 as supported on Spark. It uses current NVIDIA containers and ARM64/CUDA setup. This is direct Spark evidence, but does not establish compatibility with our exact pinned container or a particular native FP4 kernel. We must verify the actual selected kernel, memory and answer correctness during a feasibility load. There is no justified blanket claim that every Blackwell kernel supports GB10's sm121.

## Recommended additional comparisons

| Priority | Exact publisher artifact | Approximate selected weights | Weight + 32 GiB KV; remaining | Why test it; serving qualification |
| --- | --- | ---: | ---: | --- |
| 1 | `openai/gpt-oss-20b`, publisher MXFP4 | 13.76 GB / 12.81 GiB | 44.81 GiB; 79.19 GiB | New model family with inexpensive memory footprint; test low reasoning first. Official Spark support; pinned build and Harmony response handling still require a load/correctness smoke check. |
| 2 | `nvidia/Llama-3.3-70B-Instruct-NVFP4` | 42.7 GB / 39.77 GiB | 71.77 GiB; 52.23 GiB | Adds a large dense instruction model to the predominantly Qwen/Gemma comparison. Memory is plausible; dense 70B latency at eight students remains an experiment. |
| 3 | `openai/gpt-oss-120b`, publisher MXFP4 | 65.3 GB / 60.82 GiB | 92.82 GiB; 31.18 GiB | Larger MoE accuracy reference with 5.1B active parameters. Reasonable weight arithmetic, but loading/repacking peaks and actual throughput need measurement. |
| 4, conditional | `mistralai/Mistral-Small-4-119B-2603-NVFP4` | 70.8 GB / 65.94 GiB | 97.94 GiB; 26.06 GiB | New MoE family with separate instant/reasoning modes. Narrower headroom; official example uses TP2, so a single GB10 launch and kernel path are unverified. |
| 5, historical control | `deepseek-ai/DeepSeek-R1-Distill-Qwen-32B`, original BF16 | 65.527752704 GB / 61.03 GiB | 93.03 GiB; 30.97 GiB | Tests an established reasoning distillation against newer models. It remains Qwen-derived, so offers less architecture diversity and may spend much more latency on reasoning. |

These priorities are research judgments, not published ECE rankings. No candidate has demonstrated an improvement over the existing Qwen3.6 NVFP4 result on our evals.

### GPT-OSS 20B and 120B

OpenAI's [official 120B documentation](https://developers.openai.com/api/docs/models/gpt-oss-120b) specifies 117B total/5.1B active parameters, Apache 2.0, and low/medium/high reasoning. Its [Transformers guide](https://developers.openai.com/cookbook/articles/gpt-oss/run-transformers) names both exact model IDs, describes their default MXFP4 weights, and warns that BF16 materially increases memory. The larger model is a plausible single-GB10 inference candidate; its total parameter count alone is not its MXFP4 memory requirement.

The [20B file listing](https://huggingface.co/openai/gpt-oss-20b/tree/main) has three root safetensors shards whose displayed sizes sum to approximately 13.76 GB. The [120B listing](https://huggingface.co/openai/gpt-oss-120b/tree/main) has 15 root shards summing to approximately 65.3 GB. Whole-repository totals, 41.3/196 GB, include alternative `original/` and `metal/` layouts: do not treat those duplicated layouts as the required vLLM download. These are sums of rounded displayed sizes, not exact byte totals.

The [vLLM 0.30.0 model registry](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/model_executor/models/registry.py) registers `GptOssForCausalLM`; its [MXFP4 handler](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/model_executor/layers/quantization/mxfp4.py) and [backend selection](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/model_executor/layers/fused_moe/oracle/mxfp4.py) provide GPT-OSS handling and several possible kernels. Architecture registration and a general compute-capability threshold do not prove a chosen backend will work on sm121.

OpenAI's [implementation verification guide](https://developers.openai.com/cookbook/articles/gpt-oss/verifying-implementations) explains that Harmony formatting and analysis/final channel handling affect correctness. Before measuring latency, verify that the client grades the actual final response, preserves the correct chat template, and measures reasoning plus final-answer time. Use native low/medium/high efforts; do not invent an unsupported thinking-off mode. Report any changed runtime as a supplemental comparison.

### Llama 3.3 70B NVFP4

NVIDIA's [official model card](https://huggingface.co/nvidia/Llama-3.3-70B-Instruct-NVFP4) identifies this as a Model Optimizer quantization of Meta Llama 3.3 70B Instruct, with text input and 128k context. It links both NVIDIA's open-model terms and the Llama 3.3 license; it is not Apache/MIT. Its older card documents TensorRT-LLM on B200, while the newer Spark playbook above explicitly includes vLLM support. The [file listing](https://huggingface.co/nvidia/Llama-3.3-70B-Instruct-NVFP4/tree/main) is approximately 42.7 GB. Use the exact NVFP4 artifact; the BF16 70B checkpoint would exceed the unchanged serving budget. This candidate tests whether a large dense instruction model produces better explanations or error diagnosis despite likely higher compute cost.

### Mistral Small 4 119B NVFP4

The [official NVFP4 card](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603-NVFP4) gives Apache 2.0, 119B total/6.5B active parameters, 128 experts/four active, 256k context, text/image input, and `reasoning_effort="none"` or `"high"`. It recommends temperature 0.7 for high reasoning. The [published files](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603-NVFP4/tree/main) total approximately 70.8 GB. The example requires recent vLLM, `mistral_common >= 1.11.0`, `TRITON_MLA`, the Mistral reasoning parser, and TP2. This does **not** establish that TP1 is unsupported, but it leaves our single-GB10 path unproven. Classify it as a feasibility candidate until that path loads correctly within the fixed budget; never assume NVFP4 implies native sm121 W4A4 execution. The paired instant/high modes make a useful reasoning-cost comparison if it qualifies.

### DeepSeek R1 Distill Qwen 32B BF16

The [official card](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-32B) identifies the Qwen2.5-32B origin and MIT model license, with the original Qwen Apache lineage. It provides vLLM serving instructions and recommends temperature 0.5–0.7, preferably 0.6, user-contained instructions without a system prompt, and repeated trials. The [weight index](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-32B/blob/main/model.safetensors.index.json) states exactly **65,527,752,704 tensor bytes**. The Qwen2 architecture is present in the pinned vLLM registry linked above.

This is a lower-priority control, not a new release or an expected latency winner. A temperature-zero common-prompt baseline and a publisher-recommended confirmation have different purposes and should be recorded separately. Keep the original prompt dataset immutable; if following publisher prompt placement, save the exact transformation. Preserve capped/missing final answers as failures rather than extending budgets silently.

## Models to defer for this exact workload

| Model | Evidence and reason |
| --- | --- |
| `moonshotai/Moonlight-16B-A3B-Instruct` | Official [card](https://huggingface.co/moonshotai/Moonlight-16B-A3B-Instruct) is MIT, with an MoE lineage distinct from the tested Qwen models. [Files](https://huggingface.co/moonshotai/Moonlight-16B-A3B-Instruct/tree/main) are approximately 31.9 GB, but its [config](https://huggingface.co/moonshotai/Moonlight-16B-A3B-Instruct/raw/main/config.json) caps positions at **8,192**. Fits memory but does not support the unchanged 16k setting. Only a separately labeled shorter-context experiment is appropriate. |
| `moonshotai/Kimi-Linear-48B-A3B-Instruct`, publisher BF16 | The official [file listing](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct/tree/main) is approximately **98.3 GB / 91.55 GiB**. Adding 32 GiB KV leaves only **0.45 GiB** from 124 GiB before any OS or runtime overhead. Reject this original artifact for the unchanged budget. A separately verified quantized artifact or smaller KV allocation would be a different experiment. |
| `nvidia/DeepSeek-V4-Flash-nvfp4-DSpark` | [Published files](https://huggingface.co/nvidia/DeepSeek-V4-Flash-nvfp4-DSpark/tree/main) total approximately **176 GB / 163.9 GiB**, beyond one node before KV. Its [official card](https://huggingface.co/nvidia/DeepSeek-V4-Flash-nvfp4-DSpark) says **DSpark is a speculative draft module**, not a declaration of DGX Spark compatibility. Reject for resident single-GB10 inference. |
| Full Kimi K2 family | The [publisher repository](https://github.com/MoonshotAI/Kimi-K2) describes **1T total / 32B active** parameters. Four-bit weights alone have a theoretical 500 GB lower bound before scales and unquantized tensors. Low active-parameter count does not let all experts reside in 124 GiB. Out of scope without offloading or multiple nodes. |

## Next experimental gate

Each shortlisted artifact should first pass a single-node, short correctness/load check at MTP 0, with exact revision, runtime, quantization metadata, kernel line and peak memory saved. Try the pinned runtime first; preserve it and use an isolated supplemental environment if needed. Then run the existing immutable 72-question baseline at eight students and the same latency accounting. Only promising models need three-seed publisher-setting confirmation and capacity ramps. Add a separate explanation review before deciding on a tutor: the current final-answer scores already approach a ceiling and do not detect contradictory explanations or incorrect laboratory advice.
