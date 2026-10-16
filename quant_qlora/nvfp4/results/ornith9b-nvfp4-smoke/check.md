# ornith9b-nvfp4-smoke: NVFP4 checkpoint check

Checkpoint `(deleted) 16-sample prompt-only calib`. Smoke: Slurm job 835 on c002; calibration was 16 prompt-only samples, not the real set. startup 746 s includes ~9 min waiting on another job building FlashInfer FP4 kernels.

| check | result |
| --- | --- |
| FP4 kernel in vLLM log | yes: `Using FlashInferCutlassNvFp4LinearKernel for NVFP4 GEMM` |
| FP8 kernel (attention) | `Selected FlashInferFP8ScaledMMLinearKernel for MergedColumnParallelLinear`<br>`Selected FlashInferFP8ScaledMMLinearKernel for QKVParallelLinear`<br>`Selected FlashInferFP8ScaledMMLinearKernel for RowParallelLinear` |
| MTP k=1 acceptance | yes: 3691/4902 draft tokens accepted (75.3%), mean acceptance length 1.753 |
| 24-question pass (temp 0, thinking off) | NVFP4 19/24 vs bf16 21/24 |
| answer agreement vs bf16 | 0/24 identical, same pass/fail on 22/24, word-similarity mean 0.236 (median 0.226), median common prefix 0% |
| decode tok/s median (conc 8) | NVFP4 36.5 vs bf16 14.0 |
| serving_mem_gib | 48.8 |
| weights_gib | 9.6 |
| startup_s | 746 |

| category | n | bf16 pass | NVFP4 pass |
| --- | --- | --- | --- |
| concept | 5 | 5 | 5 |
| numeric | 6 | 5 | 4 |
| troubleshooting | 5 | 4 | 4 |
| code | 5 | 4 | 3 |
| long_context | 3 | 3 | 3 |

Pass/fail flips (bf16 -> NVFP4): `numeric_06_555_astable` pass->fail, `code_05_verilog_blocking_shift` pass->fail

Gates: {"fp4_kernel": true, "mtp_accepts": true, "pass_rate_within_2": true}. Raw: `check.json`, answers `answers.json`.
