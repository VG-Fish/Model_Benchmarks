# Additional ECE 2k7 recommended-model screening

All 19 selected artifacts now have a full 72-question evaluation. Sixteen used the pinned vLLM 0.30.0 runtime, two used an isolated vLLM 0.32.0 nightly fallback after pinned-runtime startup failures, and Phi-4 used a separate publisher-card sampling profile after its greedy profile failed the full-budget warmup. These profile differences are recorded below and in [model_comparison.csv](model_comparison.csv); scores are screening results, not a matched leaderboard.

GPT-OSS 20B led this single-seed screen at 72/72, 11.07 s p90 total latency and 52.94 GiB serving memory. Qwen3.5-4B scored 71/72 at 18.31 s and 48.60 GiB. Nemotron 3.5 Lightning scored 70/72 at 9.04 s and 59.77 GiB. These measurements do not include three-seed confirmation. The prior Qwen3.6-35B reference remains 72/72 at 14.19 s p90; profile, prompt and sampling differences mean the apparent GPT-OSS latency advantage needs a matched confirmation run.

The evaluation has 72 generated, public-lab-aligned ECE 2k7 questions (48 numeric and 24 multiple choice). It is not an official course or lab assessment. The set covers 12 topics; SHA256 is `4dc95ae12b845aff3f182f82ef1aaab5de44de97763cf6bedd0bd1bbdd5f4898`. Each selected result is seed 0 at concurrency 8. p90 total latency uses successful requests; capped or failed answers count as incorrect. Native reasoning has a combined 6144-token output cap; a separate 4096-token thinking cap is not enforced. Direct/off-mode results use a 2048-token output cap.

| Artifact | Profile | Correct / 72 | p90 total seconds | Serving GiB | Errors |
|---|---|---:|---:|---:|---:|
| `ornith35a3b-nvfp4-base` | Pinned | 70/72 | 27.11 | 75.76 | 0 |
| `nemo35lightning30b-nvfp4-base` | Pinned | 70/72 | 9.04 | 59.77 | 0 |
| `qwen354b-bf16-base` | Pinned | 71/72 | 18.31 | 48.60 | 0 |
| `ministral38b-fp8-base` | Nightly fallback | 64/72 | 11.10 | 47.58 | 0 |
| `granite418b-fp8-base` | Pinned | 67/72 | 18.19 | 48.39 | 0 |
| `gptoss20b-mxfp4-base` | Pinned | 72/72 | 11.07 | 52.94 | 0 |
| `ornith15native9b-bf16-base` | Pinned | 69/72 | 22.97 | 56.33 | 0 |
| `gemma4e4b-bf16-base` | Pinned | 23/72 | 8.84 | 53.35 | 0 |
| `gemma4e4b-w4a16-base` | Pinned | 28/72 | 8.58 | 50.80 | 0 |
| `lfm2524ba2b-bf16-base` | Pinned | 69/72 | 142.35 | 85.00 | 1 |
| `lfm2524ba2b-fp8-base` | Pinned | 67/72 | 88.29 | 66.77 | 1 |
| `lfm2526b-bf16-base` | Pinned | 66/72 | 37.07 | 42.89 | 1 |
| `llama3370b-nvfp4-base` | Pinned | 70/72 | 55.14 | 80.49 | 0 |
| `gptoss120b-mxfp4-base` | Pinned | 69/72 | 22.43 | 104.39 | 0 |
| `mistralsmall4119b-nvfp4-base` | Nightly fallback | 69/72 | 15.43 | 113.95 | 0 |
| `deepseekr105288b-bf16-base` | Pinned | 66/72 | 358.97 | 52.95 | 5 |
| `phi4reasoning14b-bf16-base` | Card sampling | 68/72 | 196.58 | 64.63 | 2 |
| `ornith35a3b-fp8-base` | Pinned | 70/72 | 19.79 | 77.47 | 0 |
| `granite418b-bf16-base` | Pinned | 67/72 | 34.44 | 54.39 | 0 |

The Phi-4 card-sampling screen scored 68/72. Two 6144-token length caps are counted wrong; 70 responses stopped naturally. The pinned DeepSeek R1 parser places literal `<think>` content into Phi's answer stream because the required publisher prompt already contains a closing thought tag. The rules grader strips closed thought blocks, so its score and total latency are usable; TTFA and answer-versus-reasoning token separation are not. Its run is supplemental and does not replace the failed greedy attempt.

Ministral 3 8B and Mistral Small 4 119B only completed under the isolated nightly runtime, so do not compare their speed directly with pinned-runtime rows. The latter used 113.95 GiB serving memory. Three Liquid results each have one length-capped request. DeepSeek's corrected tokenizer-interface run has five capped requests. GPT-OSS reasoning-token splits are unavailable. Gemma E4B often withholds requested final values under the common tutor prompt; see the [grading audit](../../research/additional_model_grading_audit_2026-10-20.md).

All 20 full evaluation runs, including the preserved initial DeepSeek failure, were independently regraded against the exact 72 question IDs and seed. Saved rules 1.2 pass flags and p90 totals reproduce; selected-result and preserved-run SHA256 fingerprints are included in the validation file. The complete result validation is [local_validation.json](local_validation.json), and machine status is [run_status.json](run_status.json). The focused software suite passed **313 tests** ([validation log](software_validation_2026-10-20.log)).

This completes the selected-model screen, not the broader GB10 Sweep Plan. The 144-configuration grid, MTP agreement/qualification, capacity ramps, three-seed confirmation and QLoRA/push-training work remain outstanding. The available training file is synthetic and unsuitable for the planned training runs. Research also confirms NVIDIA's Bolt 74B-A9B 24GB was already evaluated in four modes; Bolt E4B 4GB is scheduled by NVIDIA for October 23, after this October 21 check. See the [candidate research and Bolt results](../../research/additional_models_2026-10-19.md) and [NVIDIA release announcement](https://blogs.nvidia.com/blog/nemotron-3-5-super-vl/).
