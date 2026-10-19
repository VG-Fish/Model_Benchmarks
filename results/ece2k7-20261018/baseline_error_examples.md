# Baseline accuracy and answer-quality audit

This audit covers the 19 complete thinking-off, greedy, MTP-0 baselines on all 72 original supplemental ECE 20007 questions. These are questions aligned to public course topics, not an instructor's private or official assessment. All runs use seed 0 and eight concurrent requests. No model was rerun for this audit.

[category_scores.csv](category_scores.csv) contains 228 rows: 19 configurations × 12 topics. Each topic contains six questions: four numeric and two multiple choice. Scores are recomputed from question IDs, saved records, and saved grades, with request errors scored zero. Coverage, unique question/seed pairs, dataset fingerprints, stored summary scores, and per-topic grading metadata are checked independently. The saved grades are also reproduced in memory with the current rules. The CSV retains the configured tolerance and records rules version 1.1.

The 19 baselines contain 1,368 responses, 1,241 correct final answers, and one invalid response. A question changes a model's overall accuracy by 1.39 percentage points; one question changes a topic score by 16.67 points. Six questions per topic and one greedy sample do not establish broad course mastery or robustness to paraphrasing.

## Confirmed grading bug, corrected in rules 1.1

**Gemma E2B base, `ece2k7_sensor_bridge_balance`:** The model correctly derives a 3 kohm bridge resistor and ends with `Final answer: $3 \text{ k}\Omega$`. Rules 1.0 normalize this to multiple spaces around the SI prefix, fail to attach `k` to `Ω`, and fall back to the earlier incorrect estimate of 750 ohm. The recorded grade was zero despite a correct final answer. The fix accepts whitespace introduced by LaTeX wrappers between a prefix and its unit while preserving case-sensitive scale and unit checks.

Evidence: [original response](runs/gemma4e2b-bf16-base.off.mtp0/eval-20261018T215133189325/records.jsonl), [current grades](runs/gemma4e2b-bf16-base.off.mtp0/eval-20261018T215133189325/grades.jsonl). The archive helper preserves prior grading outputs under each run's `grading_history/1.0` directory before regrading.

The correction raises E2B base from **44/72 to 45/72**, and its sensors/bridges topic from 3/6 to 4/6. Read-only regrading of every locally saved complete evaluation found no other score changes from this parser fix. No tolerance, answer key, or model output changed. Regression tests cover the observed final-answer fallback and separate LaTeX wrappers for kilo-, milli-, nano-, and mega-units, including rejection of wrong scales and wrong dimensions.

## Precision policy effects retained in reported scores

Numeric questions use a **1% relative tolerance**, with no prompt instruction specifying decimal places or significant figures. The following are precision-policy effects, not additional parser failures. Their scores remain zero under the unchanged dataset rules.

For `ece2k7_diode_capacitor_ripple`, the approximation gives `0.012/(100 × 470e-6) = 0.255319... V`. Seven baselines calculate approximately 0.2553 V in the response but report **0.26 V** as their final answer, the correct value rounded to two significant figures. Its 1.8333% relative error exceeds the threshold. The affected configurations are Gemma 31B BF16, Gemma 31B GGUF, Gemma 31B W4A16, Ornith NVFP4, Qwen 3.8 27B FP8, Swift 27B BF16, and Swift 27B NVFP4. Ornith NVFP4 additionally says the corrected value agrees with the student's 0.51 V estimate; accepting its rounded final value would not validate that explanation.

For `ece2k7_scope_sine_rms`, Swift BF16 correctly calculates `3/sqrt(2) = 2.1213... V`, then rounds to **2.1 V**. Its 1.00505% relative error is just outside the threshold. Both of Swift BF16's two missed questions are affected by rounding policy. A different, explicitly defined precision policy could change its 70/72 score, but this audit does not substitute such a score or change its ranking.

The responses and grading details remain accessible by question ID in each configuration's `records.jsonl` and `grades.jsonl`; [tested_inventory.json](tested_inventory.json) maps every configuration to its run directory.

## Correct final letters can conceal incorrect or unsafe teaching

The exact-choice grader assesses the final selected letter. It does not grade explanations, instrument instructions, or safety. These are concrete false positives **if the final-answer metric is interpreted as full tutoring quality**, rather than extraction mistakes in the implemented choice rule.

All four examples below come from the [E2B LoRA response records](runs/gemma4e2b-bf16-qlora.off.mtp0/eval-20261018T220148837951/records.jsonl). Each receives one point because its final letter matches the answer key.

| Question | Passed final answer | Contradictory or incorrect explanation |
| --- | --- | --- |
| `ece2k7_scope_ground_clip` | B | The prompt explicitly earth-connects both supply negative and the scope ground clip. The answer first names the negative rail correctly, then says to move the clip to the positive rail and compare readings. That instruction would short the positive rail to common through earth. The unsupported “about 2 Vpp” comparison is also unrelated to the DC rail question. |
| `ece2k7_sensor_ldr_direction` | C | It writes the correct divider expression, then says “as R_LDR drops, this fraction gets bigger, so the output goes up.” For a positive fixed resistance, the fraction and output both decrease. Its final C says the opposite of that explanation and is correct. |
| `ece2k7_scope_ac_coupling` | A | It says a series capacitor is “a short circuit to DC but an open circuit to high frequencies.” Those limits are reversed. The opening hint and final A correctly say AC coupling blocks DC, so the response contradicts itself. |
| `ece2k7_lc_capacitor_continuity` | A | It asserts “The capacitor's current cannot change instantaneously.” Ideal capacitor voltage is continuous under finite current; its current can change instantaneously. The final option about initial capacitor voltage is correct. |

These examples warrant a separate explanation/safety rubric before using a model as a lab tutor. Their existing final-answer grades are retained. A high final-answer score alone should not be described as proof of safe or pedagogically correct tutoring.

## Real model failures and run-quality caveats

**E2B LoRA, 10/72:** The evaluation contains all 72 questions and all 72 grades. On `ece2k7_filter_lowpass_gain`, it repeats `1/√1 + 3 = ...` until the 2,048-answer-token limit. The response has `finish_reason: length` and `error: nonterminal_answer: length`, and is correctly scored zero. Job 868's failure status reflects the request-error policy; it does not mean the checkpoint was skipped. Other misses include omitted numeric results and placeholder text such as `Final answer: [Your calculated Vout] V`. Many requests explicitly ask to check a calculation and provide a corrected result, so hints that never give the requested value cannot satisfy this benchmark. Its 10/72 should not be treated as a complete measurement of tutoring quality either.

**Ornith smoke adapter, 66/72:** This existing adapter is explicitly `diagnostic_only: true` and has no four-level training gate. For example, `ece2k7_sensor_bridge_balance` ends at 750 ohm instead of 3 kohm, and `ece2k7_rl_infer_inductance` gives 100 microhenry instead of 100 millihenry. These are real value/scale errors. Its presence demonstrates evaluation of the stored artifact, not qualification as a trained deployment candidate.

**Nemotron, 71/72:** Its only baseline miss is `ece2k7_filter_highpass_topology`. For a series capacitor followed by a shunt resistor with output across the resistor, it gives `H(s)=1/(1+sRC)`, calls the network low-pass, and selects A. The circuit is high-pass, with `H(s)=sRC/(1+sRC)` and key C. This is a genuine topology error, not a grading false negative. See [response](runs/nemo74b-iq2-base.off.dfl0/eval-20261018T214846366267/records.jsonl). Its separate nightly/B12X/FlashInfer runtime and FP8 KV remain explicit in provenance.

**GGUF, 70/72:** One miss is the ripple rounding policy above; the other reports a cutoff near 10.25 kHz rather than 1.026 kHz despite using the appropriate cutoff formula. Job 886 successfully loaded and evaluated the stored GGUF using official llama.cpp commit `ff5a23376725e5a889fa0bfb987b7541dc304da0`, CUDA architecture 121, managed allocation, and no mmap. Its token-sized F16 KV allocation differs from the core fixed-memory setup, and both comparability flags are false. Earlier jobs 884 and 885 are failed setup attempts, not separate missing variants.

Other examples of correctly penalized errors include Ornith NVFP4 converting a 5 kHz period to 20 microseconds instead of 200 microseconds, and Qwen 3.6 FP8 deriving `3 kohm + 2Rx = 3Rx` but then reporting Rx = 1 kohm. These should not be removed as formatting or rounding issues.

## Inventory reconciliation and runtime comparison audit

[tested_inventory.json](tested_inventory.json) maps all **19 evaluated configurations** to their actual served checkpoint, adapter, run, job, runtime, grading version, and evidence fingerprints. They comprise **15 standalone model/format variants plus four adapter/base combinations**, using three distinct adapter artifacts. The 31B adapter is evaluated over both BF16 and W4A16 bases.

The older structural inventory's **20 structurally complete / 2 incomplete** counts refer to **22 scanned filesystem locations**, not 22 independent chat models:

- Two source Gemma snapshots also have existing resharded representations. Each logical model is evaluated through its working reshard path.
- The original 31B adapter and its existing vLLM-compatible representation are counted once as an adapter identity. The served representation includes the documented K/V compatibility mapping; this is not a claim of byte-identical directories or a new merge performed for the evaluation.
- LiLiCorr is a draft-model dependency without independent tokenizer assets, not an omitted standalone chat baseline.
- The generic safetensors scanner labels the GGUF snapshot incomplete because it has no Hugging Face `config.json`, tokenizer files, or safetensors. GGUF embeds this metadata in its own format. The successful actual runtime load and complete 72-question evaluation in job 886 supersede that scanner limitation. The initial runtime-unavailable notes in the Gemma manifest/controller predate this successful setup and are historical.

The actual current plots under [core/charts](core/charts/) use [core/frontier.csv](core/frontier.csv). Their input rows and corresponding run metadata were checked: only Ornith BF16/NVFP4, Swift BF16/NVFP4, and Qwen 3.6 NVFP4 keys appear. No GGUF, Nemotron, or smoke-adapter result enters those memory/capacity comparisons. The chart audit and exact input-row count are recorded in `tested_inventory.json`.

The earlier mixed top-level frontier is preserved as [historical_analysis/frontier_unqualified.csv](historical_analysis/frontier_unqualified.csv). It assigned memory layers to external reference runtimes and must not be used as a qualified comparison. The generic frontier code does not itself enforce the comparability flags: the verified exclusion here comes from the explicit five-key core view. Future plotting must continue to use that view or enforce runtime compatibility directly.
