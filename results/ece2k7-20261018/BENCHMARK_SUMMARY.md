# Measured ECE 2k7 results

All **19 stored model/adapter variants** completed the 72-question thinking-off evaluation. There are **37 full greedy configurations**, including all four reasoning levels for the five available core checkpoints and Nemotron. These are original lab-aligned questions, not an official course assessment. Rule grading checks final answers; explanations are not graded.

At eight concurrent students, the strongest observed baseline under the provisional 30-second p90 target is **Qwen3.6-35B-A3B NVFP4, thinking off, MTP 0**: **72/72 correct, 14.19 seconds p90**. Ornith NVFP4 off is faster at **9.64 seconds p90**, with **68/72 correct**. The full comparison is in [RESULTS.md](RESULTS.md) and [scores.csv](scores.csv).

## Three-seed sampling confirmation

Both selected configurations completed all 72 questions at each of seeds 0, 1 and 2 using their verified model-card sampling settings. Both runs have zero request errors and naturally terminated answers. This protocol differs from the temperature-zero baseline.

| Configuration, thinking off and MTP 0 | Correct | Accuracy | p90 full answer | Measured serving memory |
| --- | ---: | ---: | ---: | ---: |
| Ornith-9B NVFP4 | 197/216 | 91.20% | 12.28 s | 51.15 GiB |
| Qwen3.6-35B-A3B NVFP4 | 212/216 | 98.15% | 16.43 s | 79.18 GiB |

Coverage and raw-run paths are in [confirmation_scores.csv](confirmation_scores.csv). Memory is the benchmark's peak system-used memory minus prelaunch idle on GB10 unified memory; it is not model-weight size.

## Supplemental stress probes

These temperature-zero workloads reuse each confirmation server. They do not measure sampled-answer capacity and are not substituted into the card capacity frontier.

| Configuration | Largest passing 2k-context load | Largest passing 8k-context load | Largest passing open-loop rate |
| --- | ---: | ---: | ---: |
| Ornith-9B NVFP4 off | 35 students | 11 students | 2 requests/s, highest tested |
| Qwen3.6-35B-A3B NVFP4 off | 15 students | 7 students | 1 request/s; 2 failed latency |

The closed-loop context probes stopped at their latency boundaries. Ordinary grid ramps retain their actual stopping rule, including request errors and throughput saturation. A saturation stop provides a largest tested passing load, not proof that the next student count would fail.

## Completed run

The final Swift-27B NVFP4 depth-3 allocation, **Slurm job 913**, completed successfully in **1 hour 7 minutes 31 seconds**, earlier than its initial queue estimate. All **80 agreement checks and 80 capacity ramps** are verified, with **zero missing configurations or integrity errors**. All **20 checkpoint/reasoning depth selections** are final and verified. MTP depth 0 remains the only eligible choice at every level; rejected speculative depths remain diagnostic, and no strict agreement rule was relaxed.

Remote finalization completed at **2026-10-19 20:20 UTC**. Local downloading and validation finished at **20:22 UTC**. All 37 full greedy configurations, both 216-answer sampling confirmations and all six supplemental stress workloads are present locally. The four greedy and four confirmation charts have been regenerated. There are no remaining evaluation jobs or manual completion steps for this stored-model run.

Evidence: [finalization](finalization.json), [MTP grid validation](mtp_grid_validation.json), [baseline/card validation](completion_validation.json), [local completion verification](local_completion_verification.json), and [collector](collector_status.json).

Software validation passed **630 regression tests**, including failures for missing MTP cells, incompatible runtimes, invalid saved depth selections and premature finalizer/collector completion. See [verification evidence](verification_evidence.json) and [test log](regression_tests.log).

## Scope and quality limits

Unbuilt training, custom quantization and push checkpoints from the larger sweep plan are outside this stored-model evaluation. Original model checkpoints and adapters were preserved; no new model training or quantization was performed. Supplemental runtimes and the diagnostic smoke adapter remain outside the core frontier.

The E2B adapter scored 10/72 and produced one looping, capped answer; its failures are retained. The [answer audit](baseline_error_examples.md) also found contradictory explanations and incorrect oscilloscope advice despite correct final choices. These answer scores alone do not validate tutoring quality.
