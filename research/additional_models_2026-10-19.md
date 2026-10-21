# Additional models to test on Rowdy

Researched October 19, 2026, Indiana local time, using three parallel research agents and primary publisher cards, files, licenses, and serving documentation. This document records the recommendation research and the completed screening outcome appended below. It was checked against the completed [19-variant inventory](../results/ece2k7-20261018/tested_inventory.json).

**Start with six additions:** native Ornith-1.5-35B-A3B NVFP4, Nemotron 3.5 Lightning NVFP4, Qwen3.5-4B BF16, Ministral 3 8B Instruct FP8, Granite 4.1 8B FP8, and GPT-OSS 20B MXFP4. Add the original Ornith-1.5-9B as a matched control for the Swift derivative. These choices cover efficient challengers, smaller instruction models, and a different reasoning family. The ranking below is our experimental judgment, not a prediction of ECE scores.

The current reference is **Qwen3.6-35B-A3B NVFP4: 72/72, 14.19 s p90 at eight students**, with 212/216 correct in the three-seed publisher-sampling confirmation. The useful outcomes are equal accuracy at lower latency/memory, better capacity, or better explanations. The existing questions grade final answers and already have an accuracy ceiling. [Measured results](../results/ece2k7-20261018/BENCHMARK_SUMMARY.md), [explanation audit](../results/ece2k7-20261018/baseline_error_examples.md).

## Latest Bolt release: already tested, with follow-ups available

NVIDIA released [Nemotron 3.5 Bolt 74B-A9B 24GB](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB) on **October 15, 2026**. This is the exact IQ2 artifact already evaluated, pinned at revision `c6cc2e8ffa353403213d6b9b18aaf8eb684d705a`; it was omitted from the new-model table because it is already in the inventory. [Publisher release announcement](https://blogs.nvidia.com/blog/nemotron-3.5-super-vl/), [tested checkpoint identity](../results/ece2k7-20261018/tested_inventory.json).

| Existing Bolt configuration | Correct / 72 | p90 full answer at eight students |
| --- | ---: | ---: |
| Thinking off | 71 | 11.17 s |
| Low budget | 71 | 26.13 s |
| Medium budget | 71 | 32.38 s |
| High budget | 72 | 72.88 s |

These runs had zero request errors and used the supplemental nightly/B12X/FlashInfer runtime with FP8 KV and **DFlash disabled**. They are not qualified core runtime memory/capacity comparisons. [Measured score rows](../results/ece2k7-20261018/scores.csv), [serving/evaluation configuration](../phase0/nemotron/ece2k7.sbatch).

Useful follow-ups on this same checkpoint are a strictly gated **LiLiCorr/DFlash** comparison and a separately defined **image-based circuit/lab assessment**; neither capability is established by the completed text-only, DFlash-off score. NVIDIA documents both the vision interface and companion speculative drafter in its [Bolt model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB).

The same announcement schedules **Bolt E4B 4GB for October 23, 2026**. It belongs on the compact-model watchlist, rather than the available-to-test shortlist as of this research date. Verify published weights and serving instructions when it is released. [NVIDIA announcement](https://blogs.nvidia.com/blog/nemotron-3.5-super-vl/).

## Recommended first batch

Sizes describe selected published artifacts or tensor payloads, **not serving memory**. Decimal GB and binary GiB are labeled explicitly. All experts must be stored for these single-node MoE experiments, including experts inactive for a particular token. Runtime, KV/recurrent state, loading peaks and the operating system also occupy the roughly 124 GiB unified-memory pool.

| Order | Exact artifact | Footprint reference | First mode and reason to test |
| --- | --- | --- | --- |
| 1 | [ornith-ai/Ornith-1.5-35B-A3B-NVFP4](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-NVFP4) | Published repository **23.5 GB**; ~35B total/~3B active | Verified thinking-off template. Direct efficient-MoE challenger to Qwen3.6. Official quantization and MIT license. This original Ornith artifact was not in the stored-model run. |
| 2 | [nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4) | Published repository **21.6 GB**; 30B total/3B active | Thinking off initially. Strongest hardware-specific evidence: NVIDIA documents a single-GB10 launch. Different from the already-tested 74B Bolt. OpenMDW 1.1. |
| 3 | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | Approx. **8.68 GiB BF16 tensor payload**, including vision weights | Verified thinking off. Determine how much smaller we can go than the successful Qwen3.5-9B. Apache 2.0; start with original weights to establish the compact accuracy baseline. |
| 4 | [mistralai/Ministral-3-8B-Instruct-2512](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512) | Approx. **10.4 GB selected FP8 weight layout** | Direct instruction model from an independent family. Apache 2.0. The separate Reasoning checkpoint is a different experiment. Requires Mistral tokenizer/loading conventions. |
| 5 | [ibm-granite/granite-4.1-8b-fp8](https://huggingface.co/ibm-granite/granite-4.1-8b-fp8) | Published repository **9.63 GB** | Ordinary instruction chat. Adds an independent architecture and official FP8 conversion. Apache 2.0. Use [BF16](https://huggingface.co/ibm-granite/granite-4.1-8b) as the quantization reference if relevant. |
| 6 | [openai/gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b) | Root MXFP4 shards total approx. **13.76 GB** | Native **low reasoning**, followed by medium only if useful. New reasoning family with documented Spark support and Apache 2.0. Verify Harmony analysis/final channel extraction; there is no verified native thinking-off mode. |
| Control | [ornith-ai/Ornith-1.5-9B](https://huggingface.co/ornith-ai/Ornith-1.5-9B) | Published repository **19.3 GB BF16** | Thinking off first, then matched reasoning experiments if justified. The current `ornith9b` results actually use `ukisai/Swift-1.5-Ornith-9B`; comparing the original isolates the effect of Swift post-training. MIT. |

Size evidence: [Ornith 35B files](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-NVFP4/tree/main), [Lightning files](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4/tree/main), [Qwen parameter metadata](https://huggingface.co/api/models/Qwen/Qwen3.5-4B), [Ministral files](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512/tree/main), [Granite files](https://huggingface.co/ibm-granite/granite-4.1-8b-fp8/tree/main), [GPT-OSS files](https://huggingface.co/openai/gpt-oss-20b/tree/main), [native Ornith 9B files](https://huggingface.co/ornith-ai/Ornith-1.5-9B/tree/main).

Do not sum duplicate weight layouts when planning downloads. Ministral's repository contains a consolidated file and equivalent sharded files; select the layout required by its chosen loader. GPT-OSS also includes `original/` and `metal/` alternatives alongside the Hugging Face root shards. The whole repository total is larger than the selected serving artifact. [Ministral files](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512/tree/main), [GPT-OSS files](https://huggingface.co/openai/gpt-oss-20b/tree/main).

## Compatibility that is established, and what still needs measurement

The repo pins vLLM **0.30.0**, Transformers **5.17.0**, and `mistral-common` **1.12.0** in [uv.lock](../uv.lock). Tagged vLLM source registers the relevant Qwen3.5, NemotronH, Mistral/Ministral, Granite, GPT-OSS and Liquid architectures. Architecture registration supports trying this environment first; it does not establish that each checkpoint's quantization kernels, tokenizer path and memory allocation work on ARM64/sm121. [v0.30.0 registry](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/model_executor/models/registry.py).

Lightning has unusually concrete evidence: its publisher documents vLLM **0.27.1 on GB10**, the `nemotron_v3` parser, FlashInfer Mamba and **Marlin W4A16**. That recipe uses FP8 KV and does not use the native FP4 tensor-core path. Reusing it with a different KV type requires a fresh feasibility check; compare actual cache/state allocation and measured total memory. [Lightning instructions](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4).

Native Ornith 35B NVFP4 also uses mixed precision: its config specifies W4A16 NVFP4 expert layers and FP8 projections. Its suffix alone does not mean native W4A4 execution. Use actual selected-kernel evidence in the run manifest. [Quantization config](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-NVFP4/blob/main/hf_quant_config.json).

NVIDIA's current Spark playbook explicitly supports GPT-OSS 20B/120B MXFP4 and Llama 3.3 70B NVFP4. It uses current NVIDIA containers, so it is stronger evidence for hardware feasibility than for our exact pinned runtime. A newer runtime, if required, belongs in an isolated supplemental comparison. [NVIDIA Spark playbook](https://github.com/NVIDIA/dgx-spark-playbooks/blob/main/nvidia/vllm/README.md).

The current [reference runner](../sweep/reference_eval.py) requires an explicit `enable_thinking:false` request and records the run as off. **GPT-OSS, Liquid reasoning models and other checkpoints without a verified off switch need a model-specific request/metadata path before evaluation.** Passing an ignored template option would not establish thinking off. GPT-OSS additionally needs correct Harmony final-channel handling. [OpenAI implementation verification](https://developers.openai.com/cookbook/articles/gpt-oss/verifying-implementations).

## Second batch

| Candidate | Why it is useful | Main qualification |
| --- | --- | --- |
| [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) and [official QAT W4A16](https://huggingface.co/google/gemma-4-E4B-it-qat-w4a16-ct) | Fills the gap between the tested E2B and larger Gemma variants. | E4B is **8B total / 4.5B effective**, so budget the total checkpoint. The QAT repository is **11.5 GB**. BF16 first makes the quantization comparison interpretable. [QAT files](https://huggingface.co/google/gemma-4-E4B-it-qat-w4a16-ct/tree/main) |
| [LiquidAI/LFM2.5-24B-A2B](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B), optionally [FP8](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-FP8) | New hybrid convolution/attention MoE with 24B total / 2.45B active parameters; worthwhile for later retrieval/tool experiments. | **Always reasons**; compare total answer latency with reasoning included. FP8 repository **24.8 GB**. Native architecture support is documented, but exact GB10 kernels remain untested. Custom LFM1.0 license. [FP8 files](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-FP8/tree/main), [serving docs](https://docs.liquid.ai/deployment/gpu-inference/vllm), [license](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-FP8/blob/main/LICENSE) |
| [LiquidAI/LFM2.5-2.6B](https://huggingface.co/LiquidAI/LFM2.5-2.6B) | Very compact independent architecture, approximately **5.02 GiB BF16 tensor payload**. | Published template opens a reasoning block; off is unverified. LFM1.0. [Template](https://huggingface.co/LiquidAI/LFM2.5-2.6B/blob/main/chat_template.jinja) |
| [nvidia/Llama-3.3-70B-Instruct-NVFP4](https://huggingface.co/nvidia/Llama-3.3-70B-Instruct-NVFP4) | Larger dense instruction reference, documented for Spark. | Published repository **42.7 GB**; latency is the experiment. Llama/NVIDIA license terms. [Files](https://huggingface.co/nvidia/Llama-3.3-70B-Instruct-NVFP4/tree/main) |
| [openai/gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b) | Larger MoE accuracy/explanation reference after 20B serving is verified. | Selected MXFP4 shards approx. **65.3 GB**, with materially less loading headroom. Start with native low effort. [Files](https://huggingface.co/openai/gpt-oss-120b/tree/main) |
| [mistralai/Mistral-Small-4-119B-2603-NVFP4](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603-NVFP4) | Independent larger MoE with instant and high reasoning modes. | Published repository **70.8 GB**; official example uses TP2. Single-GB10 operation is an open feasibility question. Apache 2.0. [Files](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603-NVFP4/tree/main) |
| [deepseek-ai/DeepSeek-R1-0528-Qwen3-8B](https://huggingface.co/deepseek-ai/DeepSeek-R1-0528-Qwen3-8B) or [microsoft/Phi-4-reasoning](https://huggingface.co/microsoft/Phi-4-reasoning) | One older STEM reasoning specialist provides a useful control. | Keep reasoning and cap-hit costs visible; neither has an established thinking-off mode here. Both MIT. Lower priority than new compact direct-answer models. |

## Proposed testing sequence

1. Pin each selected artifact's immutable revision and record its license, template, tokenizer and quantization configuration. Validate structure before reserving a full benchmark allocation.
2. Run a short feasibility check with speculation and prefix caching disabled. Verify final-answer extraction, reasoning controls, the selected kernels, natural termination, peak memory, and eight concurrent requests at the existing 16,384 context limit. Preserve the pinned environment and use a separate runtime only when necessary.
3. Evaluate all 72 unchanged questions at temperature zero with the existing warmups and grading rules. Keep direct-answer and native-reasoning labels accurate; include reasoning time in full-answer latency. Record truncations and request errors. Any changed KV type/cache budget must remain explicit rather than entering a qualified memory/capacity comparison silently.
4. Advance promising models to the plan's capacity/context/open-loop probes and three publisher-sampling seeds. New model families do not inherit the core models' MTP method or agreement evidence. Test a model's actual supported speculation method only after its baseline is correct, using the existing strict agreement gate.
5. Add a separate, held-out explanation/tutoring assessment: correct units, circuit topology, lab-instrument advice, error diagnosis and helpful feedback. Preserve the completed 72-question results so changes to evaluation difficulty remain identifiable.

Further source detail is in the parallel [compact-model notes](additional_models_compact_2026-10-19.md), [STEM/MoE notes](additional_models_stem_2026-10-19.md), and [larger-model feasibility notes](additional_models_feasibility_2026-10-19.md). Those notes also document rejected or deferred artifacts: too-large DeepSeek/Kimi weights, Kimi Linear BF16 with insufficient headroom at 32 GiB KV, and Moonlight's 8k context limit.

This research leaves the completed sweep and its results unchanged. No weights were downloaded and no new Rowdy jobs were submitted.


## Rowdy screening outcome — October 21, 2026

All 19 artifacts selected from the first and second recommendation batches now have one complete 72-question screen. Sixteen ran on the pinned vLLM 0.30.0 profile; Ministral 3 8B and Mistral Small 4 119B needed the isolated vLLM 0.32 nightly; Phi-4 completed only under its separately labeled publisher-card sampling profile. The latter three are supplemental measurements, not matched pinned-profile results. Full per-model metrics, run paths, revisions and caveats are in [`model_comparison.csv`](../results/additional-ece2k7-20261019/model_comparison.csv).

GPT-OSS 20B scored 72/72 at 11.07 s p90 and 52.94 GiB serving memory; Qwen3.5-4B scored 71/72 at 18.31 s and 48.60 GiB; Nemotron 3.5 Lightning scored 70/72 at 9.04 s and 59.77 GiB. All are single-seed screens. The Phi-4 card profile scored 68/72 at 196.58 s p90, with two output-cap failures and invalid TTFA extraction. Rules 1.2 regrading, exact coverage and timing recomputation passed across all 20 full result records, including the preserved failed initial DeepSeek run. See the [campaign report](../results/additional-ece2k7-20261019/README.md) and [Phi parser diagnosis](phi_card_sampling_diagnosis_2026-10-20.md).

The NVIDIA Bolt status remains distinct from this new-model batch: Bolt 74B-A9B 24GB had already been evaluated in four modes, while NVIDIA lists Bolt E4B 4GB for October 23. No new E4B artifact was available at the October 21 check. The 144-configuration core sweep, multi-seed confirmations, MTP/capacity work and training phases remain outside this completed model screen.
