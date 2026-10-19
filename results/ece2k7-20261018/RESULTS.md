# ECE 2k7 model evaluation results

Status: **waiting_for_lanes**. Collected: 2026-10-19T18:32:25+00:00.

Every score below covers final answers to all 72 original questions at eight concurrent students, using rule grading without a judge. Explanations are not graded. Pilots and 50-question agreement checks are excluded.

## Thinking-off baselines

| Configuration | Correct | Accuracy | p90 full answer | Errors |
| --- | ---: | ---: | ---: | ---: |
| q36a3b-nvfp4-base.off.mtp0 | 72/72 | 100.00% | 14.19 s | 0 |
| qwen359b-bf16-base.off.mtp0 | 72/72 | 100.00% | 26.12 s | 0 |
| swiftv127b-bf16-base.off.mtp0 | 72/72 | 100.00% | 115.21 s | 0 |
| nemo74b-iq2-base.off.dfl0 | 71/72 | 98.61% | 11.17 s | 0 |
| ornith9b-bf16-base.off.mtp0 | 71/72 | 98.61% | 23.00 s | 0 |
| qwen36a3b-fp8-base.off.mtp0 | 71/72 | 98.61% | 29.05 s | 0 |
| swift27b-nvfp4-base-ukisai.off.mtp0 | 71/72 | 98.61% | 44.24 s | 0 |
| gemma4a4b-bf16-base.off.mtp0 | 70/72 | 97.22% | 28.27 s | 0 |
| gemma431b-gguf_ud_q4_k_xl-base.off.mtp0 | 70/72 | 97.22% | 46.52 s | 0 |
| gemma431b-bf16-qlora.off.mtp0 | 70/72 | 97.22% | 50.95 s | 0 |
| qwen3827b-fp8-base.off.mtp0 | 70/72 | 97.22% | 78.74 s | 0 |
| swift27b-bf16-base.off.mtp0 | 70/72 | 97.22% | 112.83 s | 0 |
| gemma431b-w4a16-base.off.mtp0 | 69/72 | 95.83% | 25.05 s | 0 |
| gemma431b-bf16-base.off.mtp0 | 69/72 | 95.83% | 64.94 s | 0 |
| ornith9b-nvfp4-base.off.mtp0 | 68/72 | 94.44% | 9.64 s | 0 |
| ornith9bsmoke-bf16-qlora.off.mtp0 | 66/72 | 91.67% | 21.72 s | 0 |
| gemma431b-w4a16-qlora.off.mtp0 | 64/72 | 88.89% | 19.18 s | 0 |
| gemma4e2b-bf16-base.off.mtp0 | 45/72 | 62.50% | 11.85 s | 0 |
| gemma4e2b-bf16-qlora.off.mtp0 | 10/72 | 13.89% | 3.73 s | 1 |

## Reasoning runs

| Configuration | Correct | Accuracy | p90 full answer | Errors |
| --- | ---: | ---: | ---: | ---: |
| q36a3b-nvfp4-base.medium.mtp0 | 72/72 | 100.00% | 44.00 s | 0 |
| q36a3b-nvfp4-base.high.mtp0 | 72/72 | 100.00% | 67.06 s | 0 |
| nemo74b-iq2-base.high.dfl0 | 72/72 | 100.00% | 72.88 s | 0 |
| swift27b-nvfp4-base-ukisai.medium.mtp0 | 72/72 | 100.00% | 74.14 s | 0 |
| swift27b-bf16-base.medium.mtp0 | 72/72 | 100.00% | 190.58 s | 0 |
| nemo74b-iq2-base.low.dfl0 | 71/72 | 98.61% | 26.13 s | 0 |
| ornith9b-nvfp4-base.high.mtp0 | 71/72 | 98.61% | 28.02 s | 0 |
| q36a3b-nvfp4-base.low.mtp0 | 71/72 | 98.61% | 29.36 s | 0 |
| nemo74b-iq2-base.medium.dfl0 | 71/72 | 98.61% | 32.38 s | 0 |
| swift27b-nvfp4-base-ukisai.high.mtp0 | 71/72 | 98.61% | 45.02 s | 0 |
| ornith9b-bf16-base.high.mtp0 | 71/72 | 98.61% | 65.62 s | 0 |
| swift27b-nvfp4-base-ukisai.low.mtp0 | 71/72 | 98.61% | 65.77 s | 0 |
| swift27b-bf16-base.low.mtp0 | 71/72 | 98.61% | 153.15 s | 0 |
| ornith9b-nvfp4-base.low.mtp0 | 70/72 | 97.22% | 18.18 s | 0 |
| ornith9b-nvfp4-base.medium.mtp0 | 70/72 | 97.22% | 19.06 s | 0 |
| ornith9b-bf16-base.low.mtp0 | 70/72 | 97.22% | 38.22 s | 0 |
| ornith9b-bf16-base.medium.mtp0 | 70/72 | 97.22% | 43.13 s | 0 |
| swift27b-bf16-base.high.mtp0 | 70/72 | 97.22% | 107.13 s | 0 |

## Sampling confirmation

2 configurations have complete model-card runs. Coverage and aggregate scores are in [confirmation_scores.csv](confirmation_scores.csv).

## Interpretation and scope

- Errors count incorrect. Latency percentiles use successful requests. The E2B adapter processed all questions; one looping answer reached its token limit, and its poor score is retained.
- The [answer audit](baseline_error_examples.md) found contradictory explanations in E2B adapter responses, including incorrect grounded-oscilloscope advice despite a correct final choice. Final-answer accuracy does not measure explanation quality.
- The Ornith smoke adapter is diagnostic and has no four-level training gate; Gemma adapters are supplemental references.
- Nemotron uses its separately recorded nightly/B12X runtime and FP8 KV. The GGUF run uses llama.cpp with a different KV allocation and remains outside core capacity/memory comparisons.
- Core-only frontiers and charts are in [core](core/). Their “deployed” label means a provisional benchmark selection under the default 30-second target.
- MTP depths qualify only with exact greedy agreement on every agreement question. Faster disagreeing runs remain diagnostic.
- Unbuilt QLoRA and push checkpoints are absent from this test; no training or additional model-weight downloads were performed.

Eval SHA256: `4dc95ae12b845aff3f182f82ef1aaab5de44de97763cf6bedd0bd1bbdd5f4898`. Full run paths and runtime details are in [scores.csv](scores.csv). Controller JSON/logs and [finalization.json](finalization.json) record completion and failures.
