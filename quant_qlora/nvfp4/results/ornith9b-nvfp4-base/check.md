# ornith9b-nvfp4-base: NVFP4 checkpoint check

Checkpoint `/scratch/rowdy/gopal21/gb10_sweep/ckpts/ornith9b-nvfp4-base`. Slurm job 849 on c000.rowdy.rcac.purdue.edu, 2026-10-16T02:00Z; KV pool 24G, eval conc 8, max_tokens 1024.

| check | result |
| --- | --- |
| FP4 kernel in vLLM log | yes: `Using FlashInferCutlassNvFp4LinearKernel for NVFP4 GEMM` |
| FP8 kernel (attention) | `Selected FlashInferFP8ScaledMMLinearKernel for MergedColumnParallelLinear`<br>`Selected FlashInferFP8ScaledMMLinearKernel for QKVParallelLinear`<br>`Selected FlashInferFP8ScaledMMLinearKernel for RowParallelLinear` |
| MTP k=1 acceptance | yes: 3552/4641 draft tokens accepted (76.5%), mean acceptance length 1.765 |
| 24-question pass (temp 0, thinking off) | NVFP4 21/24 vs bf16 21/24 |
| answer agreement vs bf16 | 0/24 identical, same pass/fail on 24/24, word-similarity mean 0.277 (median 0.275), median common prefix 0% |
| decode tok/s median (conc 8) | NVFP4 35.3 vs bf16 14.0 |
| serving_mem_gib | 52.1 |
| weights_gib | 9.6 |
| startup_s | 213 |

| category | n | bf16 pass | NVFP4 pass |
| --- | --- | --- | --- |
| concept | 5 | 5 | 5 |
| numeric | 6 | 5 | 5 |
| troubleshooting | 5 | 4 | 4 |
| code | 5 | 4 | 4 |
| long_context | 3 | 3 | 3 |

Gates: {"fp4_kernel": true, "mtp_accepts": true, "pass_rate_within_2": true}. Raw: `check.json`, answers `answers.json`.
