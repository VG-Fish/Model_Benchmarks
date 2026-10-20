# Additional ECE 2k7 models — run status

**In progress: all 19 immutable checkpoint downloads are verified; GPU jobs 933–935 have started.**

Connectivity to Rowdy recovered on October 20 at 17:38UTC. The tested source/configuration files were staged into the isolated source and their SHA256 fingerprints verified against the local files. The first jobs are Nemotron Lightning, Ornith35B NVFP4 and Qwen3.5-4B. The remaining models use durable per-agent queues with at most four total jobs and one idle GB10 node.

No new full results are available yet. Earlier DNS failures prevented startup but are currently resolved.

## Prepared experiment

Same 72 original ECE lab questions, SHA256 `4dc95ae12b845aff3f182f82ef1aaab5de44de97763cf6bedd0bd1bbdd5f4898`, rule grader 1.1, eight students, 16,384 context, 32G KV pool, eager execution/loading, seed 0, temperature 0, prefix/speculation off. Direct/off models allow 2,048 output tokens. Native reasoning models use a hard 6,144-token combined limit, with separate 4,096-token reasoning enforcement unverified and disabled. Lightning uses explicit FP8 KV. Native Phi hardcodes its system prompt; that prompt-fidelity limit is recorded.

The completed October 18 stored-model run remains unchanged. This batch has no inherited MTP qualification or capacity measurements.

| Artifact key | Mode | Last observed download | Evaluation |
| --- | --- | --- | --- |
| `ornith35a3b-nvfp4-base` | off | complete | starting |
| `nemo35lightning30b-nvfp4-base` | off | complete | starting |
| `qwen354b-bf16-base` | off | complete | starting |
| `ministral38b-fp8-base` | direct | complete | not_started |
| `granite418b-fp8-base` | direct | complete | not_started |
| `gptoss20b-mxfp4-base` | native-low | complete | not_started |
| `ornith15native9b-bf16-base` | off | complete | not_started |
| `gemma4e4b-bf16-base` | off | complete | not_started |
| `gemma4e4b-w4a16-base` | off | complete | not_started |
| `lfm2524ba2b-bf16-base` | native | complete | not_started |
| `lfm2524ba2b-fp8-base` | native | complete | not_started |
| `lfm2526b-bf16-base` | native | complete | not_started |
| `llama3370b-nvfp4-base` | direct | complete | not_started |
| `gptoss120b-mxfp4-base` | native-low | complete | not_started |
| `mistralsmall4119b-nvfp4-base` | direct | complete | not_started |
| `deepseekr105288b-bf16-base` | native | complete | not_started |
| `phi4reasoning14b-bf16-base` | native | complete | not_started |
| `ornith35a3b-fp8-base` | off | complete | not_started |
| `granite418b-bf16-base` | direct | complete | not_started |


## Resume locations

- Local source/config: [manifest](../../sweep/additional_models.json), [worker](../../sweep/additional_sweep.py), [evaluator](../../sweep/additional_eval.py), [queue controller](../../sweep/additional_queue.py).
- Remote source: `/scratch/rowdy/gopal21/gb10_sweep/evals/additional-ece2k7-20261019/source`.
- Remote checkpoints/receipts: sibling `checkpoints/` and `checkpoints/downloads/`.
- Remote results: `/home/gopal21/AI_ECE_Tutor/Model_Benchmarks/results/additional-ece2k7-20261019`.
- Stage the six fingerprinted source/config files after reconnecting; they contain no audit bundles or model weights. Recheck immutable download receipts before submission.
- Run one durable queue per agent, at most four total user jobs, retaining one idle GB10 node. Each queue waits for complete matching downloads and records submission intent before `sbatch`.
- Preserve failures and run any required runtime/KV fallback as a separately identified supplemental experiment.
- After jobs finish, run `python3 -m sweep.additional_sweep --manifest sweep/additional_models.json --aggregate --results-root <new-results-root>` from the source snapshot, collect only this new results directory, then repeat independent validation locally.

Software test output is saved in [software_validation.log](software_validation.log). [Source fingerprints](source_fingerprints.json) identify the exact prepared launch files. [Machine-readable status](run_status.json) distinguishes preparation from measured results.
