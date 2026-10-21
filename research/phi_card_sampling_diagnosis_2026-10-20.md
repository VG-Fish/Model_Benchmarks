# Phi-4-reasoning supplemental diagnosis — 2026-10-20

Microsoft's [official model card](https://huggingface.co/microsoft/Phi-4-reasoning#usage), verified October 20, 2026, specifies sampling with temperature 0.8, top-k 50, and top-p 0.95. It documents native reasoning with the `deepseek_r1` parser and a required detailed Thought/Solution system prompt. The pinned publisher template supplies that prompt and ignores the shared tutor system message. This profile keeps native reasoning enabled.

The original greedy attempt (Slurm 951) loaded correctly but all eight warmup requests reached the 6144-token total completion cap. They generated 49,152 tokens in 859.137 seconds; evaluation never began. The original evaluator recorded the warmup failure summary but did not persist those individual warmup texts. CPU inspection independently verified tokenizer round trips, reasoning delimiters, and EOS agreement, so no tokenizer repair is justified by current evidence.

The isolated `sweep/phi_card_profile.py` wrapper preserves the original worker's launch, provenance, eight-request full-budget warmup, smoke/full evaluation gates, grading and shutdown. Before smoke evaluation, it saves one identical actual warmup prompt at a 1024-token cap for each of greedy and publisher sampling. Each JSON includes parameters, prompt, raw reasoning/answer fields, usage counts, timing, finish reason and errors. These short probes explicitly do not qualify the 6144-token serving profile. A clean card probe or ambiguous length-only result may proceed to the proper eight-request warmup; a failed or empty terminal card response stops the attempt.

All results live in a separate `supplemental/phi-card` directory, with `sampling=card`, explicit parameters, `additional_model_baseline=false`, and `supplemental_profile=phi-publisher-card-sampling`. Original greedy results are preserved. The one-artifact supplemental manifest does not change the main 19-artifact manifest. A dedicated source copy and batch wrapper reuse the existing durable queue and its shared submission lock to preserve one idle GPU node.

Initial TDD verification: seven focused tests failed before the new module existed, then all seven passed. A further metadata test verifies that saved runs are explicitly supplemental; all eight focused tests pass. The combined profile/evaluator/worker/queue suite passed 71 tests before that final metadata test was added. Tests cover both evaluator phases' exact sampling settings, short-probe gating, persistence of raw evidence before subsequent failure, and rejection of another model artifact.

The durable `phi-card` queue started at 22:33 UTC (login PID 3608136), with the shared submission lock verified and no job submitted while only one GB10 node was idle. The isolated source retains rules 1.2 (`grade.py` SHA256 `0d10616c75b36da39ce55663117f724600b00d35389b059b1de250c7580e88b1`) and a Python 3 batch entry point. Final diagnostic and evaluation outcomes follow below.

## Live diagnosis and isolated recovery

Job 959 stopped before loading a model because the wrapper rejected the manifest's supported `phi4` family alias. The guard now uses the evaluator's canonical family mapping. A regression using the actual pinned supplemental manifest failed before that correction and passed afterward; all nine focused tests pass. The failed launch and queue state remain preserved. A remote CPU dry run verified the repaired entry point before the fresh `phi-card-r2` queue (PID 78886) started job 961 on c000 at 03:30 UTC October 21.

The actual first warmup asks about a 330-ohm resistor with 5 V across it and a quarter-watt power rating:

| Short diagnostic | Cap | Finish | Duration | Server reasoning / answer tokens | Behavior |
|---|---:|---|---:|---:|---|
| Greedy | 1024 | length | 115.0319 s | 1023 / 1 | Immediately computes about 75.8 mW, then repeats the same safety check until capped. |
| Publisher sampling | 1024 | stop | 60.2742 s | 349 / 121 | Closes its thought section and gives the correct approximately 0.076 W answer. |

These are single-prompt diagnostics, not eight-student benchmark scores. The publisher-sampling result justified proceeding to the unchanged evaluator's proper eight-request, 6144-token warmup and smoke gates.

Both probes revealed a separate **stream-extraction problem**: the server supplies reasoning usage counts but sends the literal `<think>...</think>` span inside answer content, leaving `reasoning_text` empty. This makes the recorded `ttfa_s` first-generated-token timing, not first-final-answer timing. Total completion time remains meaningful. The raw records are preserved; job 961 is allowed to proceed unchanged as an explicitly supplemental experiment.

The existing rules grader already calls `strip_reasoning()` before grading. Complete marked thought blocks are removed, and content following a remaining closing tag is retained. Thus the stream-extraction failure does not require rewriting Phi's raw answers or a new grader patch; the full score is independently recomputed through the standard rules 1.2 path after collection.

The cause is the pinned [base reasoning parser](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/reasoning/basic_parsers.py): its initial end-of-reasoning check scans the entire prompt. The [DeepSeek R1 parser](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/reasoning/deepseek_r1_reasoning_parser.py) inherits that check. Phi's mandatory system instruction includes a literal closing thought tag, so the server starts with reasoning marked ended before the new assistant response. Independent CPU checks in the exact pinned runtime confirmed this condition; the streaming client correctly supports the server's reasoning fields and does not need a repair.

A possible isolated template workaround retains every publisher-prompt token and appends one native opening `<think>` token after the final assistant header. CPU verification found the original prompt reports reasoning ended, whereas the extended prompt reports it open. The new token sequence differs only by appended ID 100350; existing tokens are identical. This is still a **generation-prompt change**, has not been validated on GPU, and must be tested and labeled as a separate profile if pursued. It is not applied to job 961, and it does not disable native reasoning.

## Final outcome and independent verification

**Job 961 completed** at approximately 04:12 UTC October 21, with Slurm accounting `COMPLETED`, exit `0:0`, elapsed **41:43**. The worker correctly reports `quality_issue` because two evaluated requests hit the completion limit. Both owned queue controllers (original PID 3608136 and retry PID 78886) are absent, and the retry queue records terminal `finished` with the model's `quality_issue` outcome. No owned queue or GPU job remains active.

| Measure | Result |
|---|---:|
| Full evaluation coverage | 72 unique source IDs, once each |
| Rules 1.2 score | **68/72 (94.44%)** |
| Natural stops | 70 |
| Completion-limit failures | 2, counted wrong |
| Successful-response p90 total time | **196.583 s** |
| Successful-response median total time | 98.1537 s |
| Serving memory | 64.63 GiB |
| Full-stage eight-request warmup | 220.644 s; max 6144 tokens; zero errors |
| Full evaluation wall time, excluding warmup | 1641.427 s |

The full run is `eval-20261021T034125767099` under `results/additional-ece2k7-20261019/supplemental/phi-card/runs/phi4reasoning14b-bf16-base.native.mtp0/`. The local tree contains the collected diagnostic, server, worker, smoke and evaluation artifacts. Metadata explicitly records `sampling=card`, temperature 0.8/top-p 0.95/top-k 50, `additional_model_baseline=false`, and `supplemental_profile=phi-publisher-card-sampling`.

Independent local validation passed `validate_run(..., strict=False)` for both smoke and full runs. Regrading every response in memory with rules 1.2 produced **zero score differences** from the saved grades: smoke 3/3 and full 68/72. The full evaluation contains exactly the original 72 IDs; all timing values are finite and nonnegative. Independently recomputed p90 is 196.58299 seconds, agreeing with the rounded saved value. The 70 natural-stop responses all contain closed thought blocks, which the standard grader removes before checking final answers.

The four misses are:

- `ece2k7_scope_sine_rms`: final 2.1 V, versus approximately 2.12132 V; its 1.005% relative error narrowly exceeds the unchanged 1% tolerance.
- `ece2k7_opamp_gain_bandwidth`: incorrectly divides 1 MHz by 21 instead of the stated noise gain 20, giving 47.6 kHz instead of 50 kHz.
- `ece2k7_rl_infer_inductance` and `ece2k7_sensor_bridge_balance`: each reaches 6144 completion tokens without closing its thought block, taking 759.5355 and 758.1508 seconds respectively. They are recorded as `nonterminal_answer: length` and receive zero.

**Interpretation limits:** this is a publisher-sampling supplemental run using Phi's mandatory system template, not the shared-prompt greedy baseline. `ttfa_s` remains invalid as first-final-answer latency because marked reasoning was streamed in content; no parser or prompt was changed during the run. Total latency remains usable. The reported p90 uses the 70 successful responses; the two approximately 759-second failures remain in the 72-question score denominator. The summary's `finish_length_rate=0` is calculated on its non-error subset and must not be interpreted as zero completion-limit failures across all 72 requests; the observed overall count is 2/72.

Remote/local raw fingerprints agree:

| Artifact | SHA256 |
|---|---|
| Full `records.jsonl` | `dca9deab6235e4636fb470d3bcd7433fc61df6b99b9cb249b79b0be683ab1054` |
| Smoke `records.jsonl` | `72bb1dce4b497fa940430f1ca7cb5170048a21ae660cfb7d63648451afa5f047` |
| Profile Python source | `2575ab80e48e4e9d67bf4dd4711dd7a5bd0e8cdc937398c9b69fdd0eb422aba9` |
| Profile manifest | `6215ce2a93a5751fe190c95992cb2960d91fb2226530827bfab53133904b15c8` |
| Profile batch wrapper | `a40b75fe13c65875ba47339095b84aad36a5bdfe156dc7d0e745a5d7db07afd8` |
| Rules 1.2 grader | `0d10616c75b36da39ce55663117f724600b00d35389b059b1de250c7580e88b1` |
| Tested token-accounting summarizer | `162c0ebb19baeb79b5b50817d721420203d463ffd0588cd9b8c214a73db6cf68` |

The original greedy attempt, failed wrapper launch, bounded raw probes, and completed supplemental results are all preserved. No original completed campaign result was modified by this recovery.
