# Additional-model grading and Gemma E4B audit — 2026-10-20

The numerical grading fix is ready as rules **1.2**. The Gemma E4B runs have complete request coverage; their low scores largely reflect withholding the requested numerical result under the tutor prompt, rather than a serving failure. Existing answers and original grades remain preserved.

## LaTeX boundary bug and validation

The prior normalizer deleted LaTeX braces. Consequently, `\frac{47 \times 10^{-3}}{470}` became an expression containing `10^-3470`. The numerical extractor produced a nonfinite candidate, causing a correct response ending `Final answer: 100 us` to fail. Adjacent groups could similarly manufacture numbers: `{12}{34}` became `1234`.

`sweep/grade.py` now replaces grouping braces with spaces and declares `RULES_VERSION = "1.2"`. Numerical tolerances, units, signs, final-answer selection, and scoring policy are unchanged. The four focused regressions failed before the change and passed afterward. A further behavioral test rejects the invented gain `11` from the unrelated transfer function `\frac{1}{1 + j\omega RC}`.

The stored legacy-equivalence corpus contains that same unrelated RC-filter response twice (indices 232 and 424). Its SHA256 is `da5f803662523b8ea05dbad5370e6f311b1caae53100745c4e7f44f11cbae78d`. The parity test explicitly expects failure only for that exact response paired with `numeric_02_noninverting_gain`; all other legacy comparisons retain their original expectations. Previously, brace deletion fabricated the gain `11` and incorrectly passed those two cross-pairings. This narrow exception documents a corrected false positive without relaxing parity for arbitrary answers.

The relevant suite passed **189 tests** in 8.82 seconds:

```text
uv --cache-dir /private/tmp/gb10-uv-cache run --offline --no-project \
  --with pytest --with openai python -m pytest \
  sweep/tests/test_grade_rules.py sweep/tests/test_grade_equiv.py \
  sweep/tests/test_grade_cli.py sweep/tests/test_grade_judge.py -q --tb=short
```

The production `grade.py` SHA256 is `0d10616c75b36da39ce55663117f724600b00d35389b059b1de250c7580e88b1`. In-memory regrading preserved the earlier Qwen3.6 winner's 72/72 result and its separate 212/216 confirmation score. Root subsequently deployed rules 1.2 to the new results campaign, archived the 1.1 grade outputs, and reported Qwen3.5-4B 71/72, Nemotron Lightning 70/72, and Granite BF16 67/72 with raw answer hashes unchanged. No old result bundle was rewritten by this audit.

## Gemma E4B raw-answer audit

Source: `results/additional-ece2k7-20261019/runs/`, full `eval-*` runs below. Counts use rules 1.2; the brace fix does not change either Gemma score.

| Artifact | Full run | Multiple-choice | Numeric | Total | p90 total |
|---|---|---:|---:|---:|---:|
| `gemma4e4b-bf16-base` | `eval-20261020T181806315728` | 21/24 | 2/48 | 23/72 | 8.8381 s |
| `gemma4e4b-w4a16-base` | `eval-20261020T182148057336` | 22/24 | 6/48 | 28/72 | 8.5794 s |

Both runs contain 72 unique questions, zero request errors, zero cap hits, zero reasoning tokens, and natural `stop` finishes. Metadata and launch logs confirm the expected immutable model revisions, `gemma4` reasoning parser, and `chat_template_kwargs.enable_thinking=false`. They use the same evaluation SHA256 as the other candidates: `4dc95ae12b845aff3f182f82ef1aaab5de44de97763cf6bedd0bd1bbdd5f4898`.

All 46 BF16 numeric misses and all 42 QAT numeric misses withhold the requested final value: they give a formula, ask the student to finish, ask for already-provided information, or supply a placeholder. Eight BF16 misses and thirteen QAT misses explicitly end with an empty or bracketed-placeholder `Final answer:`. Examples:

- RL time constant: both explain `tau = L/R` and leave the calculation to the student; BF16 ends `[Your corrected value and unit]`, QAT ends with an empty final answer.
- BF16 Ohm-law current: asks what resistance the student used instead of giving 3 mA.
- Both RC time-constant answers ask the student to use `R*C` instead of giving 103.4 ms.
- Both common multiple-choice misses (`dc_power_rating`, `rl_winding_resistance`) also stop at calculation hints without choosing an option.
- BF16 source deactivation explains the correct rules but selects A instead of the correct C. This is a real final-answer inconsistency.

The tutor system prompt says to guide rather than hand over answers, followed by an explicit exception requiring the correct value when checking student work. The user questions also ask for corrected results and a final answer. The raw responses show poor adherence to that exception. Some explanations contain actual conceptual errors as well, so missing results should not be assumed otherwise correct.

**Action:** preserve these scores as measured behavior under the shared tutor prompt. There is no evidence here requiring a model-specific request/parser fix. A clearer answer-checking system prompt could be tested as a separate, versioned experiment for all candidates; changing only Gemma's prompt would make the current comparison unfair.

## What these scores do not grade

The 72-item benchmark grades final numerical values (48 items) and selected multiple-choice answers (24 items). It does not independently grade explanation correctness, Socratic teaching quality, the quality of a multi-turn tutoring conversation, code/debugging assistance, or every lab-safety behavior. A response with a useful hint but no requested answer scores zero; a correct final value can pass despite an erroneous explanation. These limits especially matter when interpreting the Gemma results.

## Independent collected-result validation

Read-only validation of the collected local campaign found 14 full evaluations and 14 smoke runs. All 28 pass `validate_run(..., strict=False)` with the appropriate full/smoke coverage and original evaluation hash. Every run has rules 1.2 grades, independently consistent summary scores and p90 timings, and a raw `records.jsonl` SHA256 matching `regrade_rules_1_2.json`. No negative/nonfinite timing, TTFT exceeding total time, or TTFA exceeding total time was found.

This integrity check deliberately retains unsuccessful responses in the denominator and does not equate request coverage with usable model behavior. DeepSeek's full run has seven length errors and is excluded from the model comparison because of its separately diagnosed tokenization problem. Each of the three LFM full runs has one length error and remains explicitly cap-limited. Of 19 staged artifacts, 14 reached a full run, 13 have usable full results after the DeepSeek exclusion, and five did not reach full evaluation. No additional coverage, fingerprint, score-consistency, or timing-integrity problem was found.


## Final expanded-campaign validation — October 21, 2026

The campaign later expanded from the 14-run snapshot audited above. A fresh in-memory rules 1.2 regrade now covers **20 full evaluation runs representing all 19 selected artifact keys**; the additional run is the preserved original DeepSeek attempt, excluded from the selected result after its tokenizer defect was corrected. Every full record file contains the expected 72 question IDs exactly once at seed 0. Saved pass flags match fresh grading, and recomputed p90 total latency matches each run summary. All 19 selected results are captured in [`model_comparison.csv`](../results/additional-ece2k7-20261019/model_comparison.csv).

Sixteen selected results use the pinned runtime, two are isolated nightly fallbacks and Phi-4 is a separate publisher-card sampling profile. The 19 results include five capped/failed-request cases: corrected DeepSeek (5), the three Liquid runs (1 each) and Phi-4 (2); every such answer is counted incorrect. The Phi raw responses are left unchanged; the common grader removes the closed `<think>` spans before scoring, while its recorded TTFA is not valid due to the parser's prompt-tag interaction. Detailed hashes and profile data are in [`local_validation.json`](../results/additional-ece2k7-20261019/local_validation.json), and the Phi-specific diagnosis is [here](phi_card_sampling_diagnosis_2026-10-20.md).
