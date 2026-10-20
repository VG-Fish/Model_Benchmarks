# Additional STEM and efficient MoE models for the GB10 tutor benchmark

Researched 2026-10-19 (Indiana local date). Primary publisher cards, artifact listings, and versioned vLLM source were checked live. This is a research shortlist; no weights were downloaded or jobs launched.

## Recommendation and baseline

Prioritize **native Ornith-1.5-35B-A3B NVFP4**, **Nemotron-3.5-Lightning-30B-A3B NVFP4**, and **native Ornith-1.5-9B BF16**. They answer useful questions about the next speed/quality frontier and whether Swift's shorter reasoning sacrifices quality. Add one small reasoning specialist, **DeepSeek-R1-0528-Qwen3-8B**, after those. These priorities are our inference from architecture, artifact availability, and current results; no new model has an ECE2k7 result yet.

The completed [inventory](../results/ece2k7-20261018/tested_inventory.json) and [summary](../results/ece2k7-20261018/BENCHMARK_SUMMARY.md) contain 19 variants, including **Swift-1.5-Ornith-9B**, not the original Ornith publisher checkpoint. Qwen3.6 NVFP4 already scored 72/72 at 14.19 s p90 for eight students, and 212/216 across three card-sampling seeds. A replacement needs evidence of lower latency, better capacity/memory, or better explanations. Existing final-answer scores do not grade tutoring quality, and 72/72 creates an accuracy ceiling.

## Exact artifacts to consider

The sizes below are **rounded published repository sizes**, converted to GiB arithmetically; they are not measured serving memory. They include files besides weights. Resident memory also needs KV/Mamba state, activations, CUDA/runtime workspaces, and the operating system. All MoE experts remain resident: active parameters describe compute, not total storage.

| Priority | Exact publisher model ID / format | Total / active parameters | Published repository size | Why test it |
| --- | --- | --- | --- | --- |
| 1 | `ornith-ai/Ornith-1.5-35B-A3B-NVFP4` | ~35B / ~3B | 23.5 GB ≈21.9 GiB | Direct efficient-MoE challenger to Qwen3.6; official mixed quantization. [Files](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-NVFP4/tree/main) |
| 2 | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4` | 30B / 3B | 21.6 GB ≈20.1 GiB | Explicit first-party single-GB10 recipe and controllable reasoning. [Files](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4/tree/main) |
| 3 | `ornith-ai/Ornith-1.5-9B` (BF16) | ~9B dense | 19.3 GB ≈18.0 GiB | Compare native model with the tested Swift derivative without introducing quantization. [Files](https://huggingface.co/ornith-ai/Ornith-1.5-9B/tree/main) |
| 4 | `deepseek-ai/DeepSeek-R1-0528-Qwen3-8B` (BF16) | ~8B dense | 16.4 GB ≈15.3 GiB | Small mathematical-reasoning control with a different post-training recipe. [Files](https://huggingface.co/deepseek-ai/DeepSeek-R1-0528-Qwen3-8B/tree/main) |
| Conditional | `ornith-ai/Ornith-1.5-35B-A3B-FP8` | ~35B / ~3B | 39.4 GB ≈36.7 GiB | Determine whether NVFP4 loses ECE accuracy; more headroom than BF16. [Files](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-FP8/tree/main) |
| Second wave | `microsoft/Phi-4-reasoning` (BF16) | 14B dense | 29.3 GB ≈27.3 GiB | STEM reasoning comparison that fits with ample memory. [Files](https://huggingface.co/microsoft/Phi-4-reasoning/tree/main) |
| Conditional | `microsoft/Phi-4-reasoning-plus` (BF16) | 14B dense | 29.3 GB ≈27.3 GiB | Accuracy-oriented RL comparison if ordinary Phi-4-reasoning has relevant errors. [Files](https://huggingface.co/microsoft/Phi-4-reasoning-plus/tree/main) |

## Ornith: test the original models before further distillation

The publisher's August 2026 release includes 9B dense and 35B MoE models. Reported GPQA Diamond scores are 86.4 and 89.2 respectively, under the publisher's evaluation setup; those are candidate-selection signals, not predictions of circuit-lab accuracy. [Official release](https://ornith.ai/ornith_1_5.html)

Both native checkpoints are **MIT**. Their cards specify Transformers ≥5.8.1 and vLLM ≥0.19.1, below the pinned 5.17.0/0.30.0 versions. Default reasoning uses `<think>` blocks with the `qwen3` parser. The 9B card recommends temperature 1.0/top-p .95/top-k20/presence penalty1.5 for general tasks; the 35B card recommends temperature .6/top-p .95/top-k20 generally, or 1.0 for reported benchmarks. [9B card](https://huggingface.co/ornith-ai/Ornith-1.5-9B), [35B card](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B)

Both native templates explicitly implement `enable_thinking: false` by preclosing the thinking block. Use each checkpoint's own template and smoke-test extraction before assigning an “off” label; retaining Swift's template would invalidate this comparison. [9B template](https://huggingface.co/ornith-ai/Ornith-1.5-9B/blob/main/chat_template.jinja), [35B template](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B/blob/main/chat_template.jinja)

The official NVFP4 artifact is mixed precision: its config specifies **W4A16_NVFP4 experts/shared experts and FP8 projection layers**, with FP8 KV metadata. It is not a blanket W4A4 export. The FP8 alternative uses compressed-tensors, dynamic token activation scales, and channel weight scales, leaving several modules unquantized. Verify the actual selected SM121 kernels rather than treating the repository suffix as a compute-path guarantee. [NVFP4 config](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-NVFP4/blob/main/hf_quant_config.json), [FP8 config](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-FP8/blob/main/config.json)

## Nemotron Lightning: particularly well matched to Rowdy

NVIDIA lists the August 11, 2026 model as a 30B-total/3B-active Mamba-2/MoE/attention hybrid, licensed **OpenMDW 1.1**, with a single-DGX-Spark/GB10 deployment. The 74B Bolt already tested is a different checkpoint. [Official NVIDIA model card](https://build.nvidia.com/nvidia/nemotron-3.5-lightning-30b-a3b/modelcard)

The official GB10 recipe uses vLLM **0.27.1**, Marlin W4A16, FlashInfer Mamba, FP8 KV, and the `nemotron_v3` reasoning parser; it explicitly says GB10 does **not** take the native FP4 tensor-core path in that recipe. It supports `chat_template_kwargs.enable_thinking: false` for direct answers and recommends temperature1/top-p .95. DSpark is a separate optional drafter. [Publisher deployment/control instructions](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4), [actual chat template](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4/blob/main/chat_template.jinja)

Inference: start with the existing vLLM0.30.0 environment, no speculation, prefix caching off, the existing16K context, and a measured cache budget. NVIDIA's default1M context and enabled prefix caching do not match this benchmark. A separate DSpark run only becomes comparable after the sweep's answer-agreement gate; an official speed claim cannot substitute for that gate. Mamba state also means a fixed KV allocation alone does not guarantee equal total cache/state memory.

## Smaller reasoning controls

**DeepSeek-R1-0528-Qwen3-8B:** the official May2025-generation checkpoint distills R1-0528 reasoning into Qwen3-8B, uses MIT, and reports AIME24 86.0/AIME25 76.3/GPQA61.1. Its architecture is Qwen3-8B, but its tokenizer/config must come from DeepSeek's repository. The card supports a system prompt and no longer requires manually inserting `<think>`. It reports temperature .6/top-p .95 with much larger generation limits than our sweep. This is useful as a small reasoning reference, with possible latency/cap penalties; do not assume a working thinking-off switch. [Official card](https://huggingface.co/deepseek-ai/DeepSeek-R1-0528-Qwen3-8B)

**Phi-4-reasoning / reasoning-plus:** both released April30,2025, MIT,14B dense,32K context. Their cards use ChatML with a specific system prompt and recommend temperature .8/top-k50/top-p .95. Run the shared tutor prompt for the main comparison and label any separate publisher-prompt reproduction; changing only Phi's task instructions would confound the main scores. [Phi-4-reasoning card](https://huggingface.co/microsoft/Phi-4-reasoning)

The plus variant adds RL and generates about50% more tokens on average according to Microsoft. Its card documents the `deepseek_r1` reasoning parser. That makes it an accuracy-oriented second-wave control, after the ordinary version establishes whether this older family adds value here. Neither card establishes the sweep's four native effort levels; test documented reasoning rather than silently treating an unsupported switch as off. [Phi-4-reasoning-plus card](https://huggingface.co/microsoft/Phi-4-reasoning-plus)

## Runtime and evaluation gates

Versioned vLLM0.30.0 source registers NemotronH, Phi3, Qwen3, Qwen3.5 dense, and Qwen3.5 MoE architectures. This is evidence of native architecture support, **not proof that every quantized checkpoint and SM121 kernel combination works**. No newer runtime is established as necessary by the sources above. If a launch demands one, isolate it and label results as a supplemental runtime. [Pinned vLLM registry](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/model_executor/models/registry.py)

The pinned source also registers the `nemotron_v3`, `qwen3`, and `deepseek_r1` reasoning parsers used in these serving recommendations. [Pinned parser registry](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/reasoning/__init__.py)

Recommended execution order if testing proceeds:

1. Resolve immutable model revisions, save card/template/quant configs and license metadata, and validate checkpoint structure.
2. Smoke-test role formatting, terminal answer extraction, reasoning boundaries, actual kernels, and eight concurrent students under the124GiB shared-memory limit. Published artifact size is only a screening check.
3. Run the unchanged72-question greedy baseline with prefix caching off, existing warmups and answer limit. Record all truncations. Apply reasoning budgets only after parser-forced endings work for that model.
4. Expand contenders to the plan's capacity/context/arrival tests and three card-sampling seeds. Keep speculation disabled until agreement is independently established.
5. Add an explanation rubric and harder unseen circuit questions before concluding that a new model improves tutoring: the current winner already saturates this small final-answer set.

No speed or capacity forecast is claimed for these new models. Publisher benchmarks use different prompts, generation budgets, sampling, and hardware from our ECE lab workload.
