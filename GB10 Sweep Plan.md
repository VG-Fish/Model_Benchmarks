# GB10 Pareto Sweep Plan

Oct 14, 2026 · @VGopal

We will run ukisai's two Swift-1.5 models through every combination of weight format, QLoRA, reasoning level and MTP draft depth. One reference model, NVIDIA's NVFP4 build of Qwen3.6-35B-A3B, joins without QLoRA, for 144 configurations. All of them run through one eval set on the GB10 nodes, and we keep only those on the accuracy-versus-latency Pareto frontier.

We stay with ukisai's Swift models because they are very efficient and still perform well. A newer model replaces one only if it is at least moderately better. We will also push Ornith-9B as far as post-training and augmentation allow.

## At a glance

&#91;embedded content: pipeline · build lane and serve lane, 8 steps\]

The model, QLoRA and weight format are fixed when a checkpoint is built. Reasoning level and MTP depth are set at serving time, so each of the 8 core checkpoints covers 16 configurations.

## Test matrix

The core grid is 2 models × 2 weight formats × 2 QLoRA states × 4 reasoning levels × 4 MTP depths = 128 configurations. They need only 32 vLLM launches, because the reasoning level is set per request.

| Factor | Levels | Changes accuracy? | How it is set |
| --- | --- | --- | --- |
| Model | Swift-1.5-Ornith-9B, Swift-1.5-Qwen3.8-27B | Yes | New server |
| Weights | bf16, NVFP4 | Yes | New checkpoint and server |
| QLoRA | None, adapter merged into the weights | Yes | New checkpoint and server |
| Reasoning | Off, low, medium, high | Yes | Per request, same server |
| MTP draft tokens | 0 (off), 1, 2, 3 | No, when decoding is correct | Server flag |

One reference model, NVIDIA's NVFP4 build of Qwen3.6-35B-A3B, joins without QLoRA: 4 reasoning levels × 4 MTP depths = 16 configurations, for 144 in total. Ornith-9B also gets the push options in the next section.

Notes on the choices:

- **We use Swift-1.5-Qwen3.8-27B, not the v1 Swift-Qwen3.8-27b we benchmarked.** It is ukisai's newer release (2026-09-16) and has an official NVFP4 build.
- **Swift-1.5-Qwen3.8-Flash-Next is out.** Its NVFP4 build alone is 186.5 GB, more than a GB10 node's 124 GiB.
- **Every MTP run doubles as a decoding check.** At temperature 0, its answers must match the MTP-0 run's question by question.

Cost estimate, assuming 200 eval questions at 8 concurrent requests (to be redone once the real eval size is known). Depths 1 to 3 first get a 50-question agreement check; full evals then run only at MTP 0 and the best depth:

| Part | Node-hours |
| --- | --- |
| 9B grid (16 launches) | about 15 |
| 27B grid (16 launches) | about 35 |
| Qwen3.6-35B-A3B reference (4 launches) | about 5 |
| Checkpoints and QLoRA training | about 25 |
| **Total, before the Ornith-9B push options** | **about 80, or under a day on four GB10 nodes** |

The best depth is the one that finishes prompts fastest overall, as defined under MTP. The stress ramps in the student workload sim come on top of these node-hours.

## Pushing Ornith-9B

Ornith-9B gets extra options on top of the grid, to see how close the small model can get to the 27B. Each picked option is tested in the 9B's best weight format from the core grid, at all four reasoning levels. Options that help are then stacked into one "max 9B" checkpoint.

| Option | What it changes | Why it may help | Extra cost |
| --- | --- | --- | --- |
| **Distil from Swift-27B** | Train on the 27B's graded, correct traces instead of the 9B's own | The 27B gets more course questions right, so the 9B learns from better answers | 27B trace generation, then one 9B training run (about 3 hours for 3 million tokens) |
| **bf16 LoRA at rank 64** | Train the adapter on the bf16 9B (about 18 GB) instead of an NF4 copy, at rank 64 instead of 16 | The adapter stops learning NF4's rounding errors, and the higher rank holds more behavior | About one 9B training run |
| **Preference tuning** | After fine-tuning, sample several answers per question, grade them, and train toward the correct, shorter ones (DPO, or GRPO with a correctness reward) | Can raise accuracy and cut thinking length at once | The most expensive: several sampling rounds plus training, and an automatic grader |
| **NVFP4 quantization-aware distillation** | After quantizing, briefly train the NVFP4 9B to match the bf16 9B's outputs, with ModelOpt | 4-bit activations hurt small models most; this wins back some of that loss | A short training run per NVFP4 checkpoint |
| **Bigger thinking cap** | Raise the 9B's cap at the high level from 4,096 to 8,192 thinking tokens | The 9B decodes about 3× faster than the 27B (13.7 vs 4.8 tok/s), so it can afford longer thoughts | None to build; set per request |
| **Tool calls** | Let the 9B call tools through MCP servers, starting with a calculator and Python (SymPy). The harness treats every tool the same way, so tools can be added or swapped later | Small models slip on multi-step arithmetic; a tool removes those slips | One-time harness work that covers any tool; each tool call adds a round trip |
| **Best-of-3 voting** | Sample 3 answers and keep the majority answer | Often lifts accuracy on questions with one right answer | About 3× the tokens per question; runs at the model card's sampling, not temperature 0 |

The first four are training; the last three change only how the 9B is served. Each 9B launch adds about 1 node-hour of evals on top of the training time.

The four training options add five 9B checkpoints. The first four each change one thing from the core 9B QLoRA checkpoint, so each effect shows on its own. The fifth stacks the ones that helped.

| Checkpoint | Starts from | What is trained | Training data |
| --- | --- | --- | --- |
| **9B-distil** | bf16 Ornith-9B | QLoRA adapter on an NF4 copy, rank 16, as in the core grid | The 27B's correct traces at each level, keeping the shortest correct one per question |
| **9B-lora64** | bf16 Ornith-9B | LoRA adapter on the bf16 weights, rank 64 | The core QLoRA data: the 9B's own correct traces |
| **9B-pref** | Core 9B QLoRA checkpoint, merged, bf16 | DPO or GRPO adapter on the bf16 weights | Several graded samples per training question from that checkpoint |
| **9B-QAD** | Core 9B QLoRA checkpoint, NVFP4 | The NVFP4 weights, trained with ModelOpt to match the bf16 checkpoint's outputs | The core QLoRA training prompts |
| **9B-max** | bf16 Ornith-9B | The options that helped, in order: distillation data with the better adapter type, then preference tuning, then QAD if NVFP4 | Whatever the kept options used |

Every checkpoint is built in the 9B's best format from the core grid; 9B-QAD exists only if that format is NVFP4. Each goes through the same steps as the core QLoRA checkpoints:

1. **Merge shard by shard,** keeping `mtp.*` (QLoRA step 5). 9B-QAD skips this, since it has no adapter.
2. **Quantize with the NVFP4 recipe** when NVFP4 is the format, including its checks against bf16. 9B-QAD trains after this step, then repeats the checks.
3. **Check MTP acceptance at depth 1,** and refresh the head if it drops by more than about 10 points (see MTP).
4. **Pass the QLoRA gate:** thinking tokens on the 30 pilot questions within 20% of the untuned model's, at every level.
5. **Evaluate like the grid:** 4 launches, one per MTP depth, at all four reasoning levels. That is 16 configurations per checkpoint, 80 in all.

The three serving options add no checkpoints. They run as extra configurations on existing 9B checkpoints; the tool option also needs vLLM's tool-calling flags at launch and the MCP servers it calls.

Better retrieval would also help, but it changes the input for every model, so it belongs to the shared eval setup.

## NVFP4

NVFP4 runs natively on GB10. vLLM 0.30 reports CUTLASS FP4 support on sm\_121. On 2026-10-14, a test on one node (`quant_qlora/nvfp4/fp4_kernel_check.py`) measured the FP4 kernel against bf16 on a 4,096 → 12,288 projection:

| Case | bf16 | NVFP4 | Speedup |
| --- | --- | --- | --- |
| 1 token (decode) | 0.572 ms | 0.280 ms | 2.05× |
| 4,096 tokens (prefill) | 4.730 ms | 1.502 ms | 3.15× |

**Decode may gain less than weight-only 4-bit.** At one token the FP4 kernel read only about 100 GB/s of weights, under half of GB10's 273 GB/s. Gemma's weight-only 4-bit build reached 2.9× in the full model. vLLM also has a weight-only FP4 path (Marlin); Phase 0 checks whether an NVFP4 checkpoint can use it, and which path is faster at 1 and 8 students.

Where each NVFP4 checkpoint comes from:

| Model | Without QLoRA | With QLoRA |
| --- | --- | --- |
| Swift-1.5-Ornith-9B | We quantize it (ukisai ships only GGUF) | We quantize the merged model |
| Swift-1.5-Qwen3.8-27B | We quantize it; ukisai's 22 GB build is an extra reference point | We quantize the merged model |
| Qwen3.6-35B-A3B | `nvidia/Qwen3.6-35B-A3B-NVFP4` (23.5 GB) | Not tested |

We quantize the 27B model ourselves even though ukisai has a build. With and without QLoRA must share one recipe, or the frontier mixes quantizer quality with fine-tuning effects.

The five Ornith-9B push checkpoints use this recipe too when NVFP4 is the 9B's format. 9B-QAD starts from the core 9B QLoRA NVFP4 checkpoint and trains it after step 6 (see Pushing Ornith-9B).

Recipe:

1. **Use NVIDIA ModelOpt.** It made both the ukisai and NVIDIA builds, and vLLM loads its output as `modelopt`. Install it in its own venv so the serving venv's transformers 5.17 stays untouched. Neither ModelOpt nor llm-compressor is installed today.
2. **Start from bf16 safetensors, never GGUF.** GGUF files are already quantized, so converting one stacks two rounds of rounding error.
3. **Calibrate on about 512 course-style samples.** Use lab-manual excerpts like the loadgen prompts, rendered with each model's chat template, half of them with thinking traces.
4. **Keep the lm\_head, embeddings, MTP layer and vision tower in bf16.** The ukisai and NVIDIA builds also exclude `mtp*`.
5. **Put the MTP weights back.** Transformers drops `mtp.*` tensors on load (`_keys_to_ignore_on_load_unexpected = [r"^mtp.*"]` in its Qwen3.5 code), so any export through it loses them. Copy them from the bf16 source into the output shards and index.
6. **Check each checkpoint before the full evals.** The vLLM log must name the FP4 kernel. Then compare its answers with bf16 on the existing 24-question set (`quant_compare/eval_set.jsonl`).

Expected single-student decode, estimated from the kernel test: Ornith-9B 13.7 → about 22–28 tok/s, and Swift-27B 4.8 → about 9–12 tok/s. Prefill-heavy load (8 students, 8k prompts) should gain the most. The accuracy cost is unknown until the evals; 4-bit activations usually hurt small models more than large ones.

## MTP

Every model in the grid already ships a draft head, so MTP depths 1–3 need no training to start. The draft guesses k tokens ahead and the full model checks them all in one pass. Accepted guesses are free tokens, and the output does not change.

All three models ship one built-in MTP layer, turned on in vLLM with `--speculative-config '{"method":"mtp","num_speculative_tokens":k}'`.

vLLM 0.30 has a Qwen3.5 MTP drafter (`qwen3_5_mtp`). Getting to several heads takes three steps:

1. **Depth 1, 2 and 3 with the one built-in layer.** vLLM runs the same layer k times and warns that acceptance can drop for k > 1. This is the grid's MTP factor.
2. **Refresh the head after QLoRA or any push training.** The head learned from the base model's hidden states, and fine-tuning shifts them. If acceptance at depth 1 drops by more than about 10 points, train only the MTP layer for one epoch on the tuned model's own outputs, with everything else frozen.
3. **Train extra heads only if acceptance falls off at depth 2–3.** vLLM reads the layer count from `mtp_num_hidden_layers`, so a checkpoint with more MTP layers should load the same way; Phase 0 confirms this. Train each new layer by the same self-distillation. This is a stretch goal that would add a "trained heads" level to the MTP factor.

Measure acceptance from vLLM's speculative-decoding metrics during the eval runs and at every step of the stress ramp. Both use real eval questions that end naturally; loadgen's `ignore_eos` prompts would mislead, because a draft predicts text past the natural end badly.

**The best depth is the one that finishes prompts fastest overall.** For each checkpoint and reasoning level, it is the depth with the lowest p90 time to the full answer in its 50-question check, at the reference load of 8 students. A depth whose answers differ from MTP 0 is out, however fast it is.

Only that end-to-end time counts. A deeper draft can be slower per step yet win by getting more tokens accepted, and a high acceptance rate can still lose. At temperature 0 every depth writes the same answer, so the times compare directly.

The MTP layer stays bf16 in every NVFP4 checkpoint. vLLM's thinking-budget code tracks speculative tokens, so MTP and reasoning budgets should combine; Phase 0 confirms that too.

## Reasoning levels

Every model gets four levels: off, low, medium and high. Swift-27B has its own effort setting; the other models get vLLM thinking-token budgets. Each frontier point is labelled with the mechanism it used, because a budget cuts a thought off mid-way while a native effort level changes how the model plans.

| Model | Off | Low | Medium | High |
| --- | --- | --- | --- | --- |
| Swift-1.5-Qwen3.8-27B | `enable_thinking: false` | `reasoning_effort: "low"` | `"medium"` | `"xhigh"` (its default) |
| Swift-1.5-Ornith-9B | `enable_thinking: false` | Budget = 25th percentile | Budget = median | Cap only |
| Qwen3.6-35B-A3B | `enable_thinking: false` | Budget = 25th percentile | Budget = median | Cap only |

- **How it is sent:** effort levels go in `chat_template_kwargs`. Budgets use vLLM 0.30's per-request `thinking_token_budget` field, which forces the end-of-thinking token once the budget is spent. The answer follows as normal.
- **How budgets are set:** run each model with thinking on over 30 pilot questions and take the 25th percentile and the median of its own thinking length. Our 6-question probe gives a sense of scale: Ornith-9B averaged 320 thinking tokens and Qwen3.6-35B-A3B 1,455. Every checkpoint of a model, QLoRA and push checkpoints included, uses the untuned model's budgets, so "low" and "medium" mean the same token counts across them and their points stay comparable.
- **A cap on every thinking level:** a 4,096-token budget, the same cap as the sweep's thinking probe, bounds the worst-case wait. The results record how often each configuration hits it. The one exception is the Bigger thinking cap push option, which raises Ornith-9B's cap at the high level to 8,192 tokens.
- **Still to confirm:** the `reasoning_effort` values come from the v1 Swift-Qwen3.8-27b chat template (`xhigh`, `medium`, `low`); check that Swift-1.5's template matches. Also check that the budget's forced end-of-thinking token renders correctly in the Qwen3.5 template.

## QLoRA

QLoRA trains an adapter on a 4-bit NF4 copy of each model. The adapter is then merged into the bf16 weights, before any NVFP4 step. We will not serve an adapter on top of NVFP4 weights, for two reasons:

- **It would correct the wrong errors.** The adapter learned to compensate for NF4's rounding, which differs from NVFP4's.
- **It is slower.** vLLM's LoRA path adds work on every token.

Steps:

1. **Build training data that is separate from the evals.** No eval question or close paraphrase goes into training. Where the data comes from is an open question below.
2. **Generate reasoning traces with each model itself.** Sample it at every reasoning level, grade the answers, and keep only correct traces whose thinking ended on its own. A trace cut off by a thinking budget or the cap is dropped, here and in every push training set.
   - Training on its own short traces preserves ukisai's token savings; answer-only data such as the current `qlora/data/train.jsonl` can erase them.
   - Mix the four levels about equally, thinking-off included.
3. **Train for behavior, not facts.** Facts come from the retrieved lab-manual context. The earlier demo raised fact recall from 6% to 83% only by memorizing made-up lab facts. Train for format, guiding instead of answering, tone, and correct use of the provided context.
4. **Train with the existing `qlora/train_qlora.py`.** It uses a bitsandbytes NF4 base and computes loss on assistant tokens only.
   - Start from the Gemma 4 31B run's settings: r 16, alpha 32, lr 1e-4, 2 epochs, batch 8.
   - Raise the 512-token sequence limit to fit thinking traces.
   - Redefine the target modules for Qwen3.5, which mixes linear-attention and full-attention layers. List its projection names with `qlora/inspect_model.py`.
   - **Push training:** 9B-distil runs this script as is, on the 27B's traces. 9B-lora64 needs a bf16-base mode at rank 64, and 9B-pref a DPO or GRPO trainer on the merged bf16 checkpoint. 9B-QAD trains through ModelOpt instead, and 9B-max reuses whichever of these it stacks.
5. **Merge one shard at a time.** The current `serving/merge_adapter.py` loads the whole model through transformers. That drops `mtp.*`, and its peak is about twice the bf16 size: around 110 GB for the 27B model against a 124 GiB pool. A shard-wise merge adds the scaled LoRA delta to each targeted weight, copies `mtp.*` unchanged, and needs only one shard in memory.
6. **Quantize the merged checkpoint with the same NVFP4 recipe.** Refresh the MTP head if acceptance drops (see MTP).
7. **Gate before the evals.** At every level, thinking tokens on the 30 pilot questions must stay within 20% of the untuned model's.

Training time scales with tokens. The Gemma 4 31B demo trained at 103 tok/s, so 3 million tokens (for example 2,000 examples of 1,500 tokens) would take about 8 hours on one node at 27–31B size. The 9B model should take roughly a third of that.

## Evals and the Pareto frontier

A configuration is on the latency frontier when no other one is at least as accurate and at least as fast, and strictly better on one of the two. The capacity and memory frontiers run the same test with max students or serving memory in place of speed. Accuracy and latency come from the same eval run.

Run rules for every configuration:

- **Warm-up before every test run.** Each eval, MTP agreement check and ramp step first runs one question per concurrent student at its own load, from outside the eval set. None of these are recorded, so one-time startup costs stay out of the timings.
- **Same inputs everywhere.** Every run gets the same questions, system prompt and retrieved context, each model's own chat template, and prefix caching off as in the sweep.
- **Tool calls go through MCP.** The harness reaches every tool through MCP servers behind one generic interface, so a tool can be added or swapped without changing the harness, the grader or these rules. Tools must return the same result for the same call, so temperature-0 runs stay exact-match checks. Time spent in tools counts toward latency, and each call is logged with its tool, arguments and round-trip time.
- **Temperature 0 across the grid.** This cuts noise between configurations and turns every MTP run into an exact-match check. Frontier picks are then re-run with each model card's recommended sampling, 3 seeds, to confirm.
- **A reference load of 8 students.** Each eval runs closed loop at 8 concurrent streaming requests, and the frontier's latency comes from this load. Per question it records time to first token, time to first answer token, total time, thinking tokens and answer tokens, using loadgen's timing code.
- **A stress ramp per configuration.** The student workload sim adds students until the configuration breaks, and records its max students.
- **Rule-based grading, with an optional LLM judge.** Answers are graded by rules first: exact match, numeric tolerance or a rubric check. A flag (`--judge <model>`) turns on an LLM judge for answers the rules cannot grade, such as explanations. The judge grades against a fixed rubric at temperature 0, its model is never one under test, so no model grades its own answers, and it runs after each run, so it never adds to latency. It is on or off for the whole sweep, so every score stays comparable. The same grader, judge included when on, also grades QLoRA training traces and 9B-pref's samples.

Three Ornith-9B push options are exceptions. The tool option adds a tool list to the inputs, the same one for every tool configuration. The bigger thinking cap raises the high level's cap to 8,192 tokens. Best-of-3 samples at the model card's settings, so it gets no exact-match check, and its time to the full answer runs until all three answers finish.

One row per configuration goes into `results/frontier.csv`:

| Metric | Role |
| --- | --- |
| Eval score | y-axis of every frontier |
| p90 time to the full answer, 8 students | Latency frontier x-axis |
| Max students under the latency target | Capacity frontier x-axis |
| Serving memory (GiB) | Memory frontier x-axis, for sharing a node between models |
| Pareto layer on each frontier | Picks the top k for each chart; layer 1 is the frontier itself |
| Thinking tokens (mean, p90) and how often the cap is hit | Explains latency |
| MTP mean acceptance length | Explains latency |
| Tool calls per question and time spent in tools | Explains latency for tool configurations |
| Exact-match rate against the MTP-0 run | Decoding check; should be about 100% |

Deciding dominance with noise:

1. **Accuracy:** paired bootstrap over questions, 10,000 resamples. A difference whose 95% interval includes zero is a tie.
2. **Latency, memory and capacity:** a p90 or memory difference under 5% is a tie. Max students within 10% of each other are a tie.
3. **Dominance:** on each frontier, a configuration is dominated only when another beats it outside the tie band on one axis, and ties or beats it on the other.

Each frontier gets its own chart, with eval score on the y-axis:

| Chart | x-axis | Configurations | Question it answers |
| --- | --- | --- | --- |
| Latency | p90 time to the full answer, 8 students | All | Which configuration is most accurate for its speed |
| Capacity | Max students | All | How many students each one serves before it breaks |
| Memory | Serving memory (GiB) | All | Which ones fit beside another model on one node |
| Ornith-9B | p90 time to the full answer, 8 students | Core 9B, push checkpoints and serving options, with the 27B's latency frontier as a reference line | How close the push options bring the 9B to the 27B |

**Each chart shows only the top k configurations,** with k passed to the chart script (`--top-k`). Configurations are ranked by Pareto layer on that chart's two axes: the frontier first, then the frontier of what remains, and so on, with ties inside a layer going to the higher eval score. Frontiers are still computed over every configuration; k only limits what is drawn. Each file name carries the chart and k, such as `charts/latency_top15.png`, so charts for different k sit side by side.

With at most k points, every marker is labelled with its configuration name. Colour shows the model, filled markers are NVFP4 and hollow ones bf16, and the shape shows the training: circle for none, square for QLoRA, diamond for a push checkpoint. A serving option gets a dashed outline.

The deployed configuration is the most accurate point on the latency frontier under the team's latency target.

## Student workload sim

Every configuration gets a stress ramp that adds students until it breaks, so we learn how far each one goes, not only how it does at 8. The sim replaces the loadgen speed card. It uses real eval questions that end naturally, which keeps the MTP numbers honest.

| Knob | Setting |
| --- | --- |
| Students at once | 1, 2, 4, 8, 16, 32 and up, doubling until a step fails, then a binary search between the last passing count and the failing one |
| Step length | After the warm-up, every student finishes N questions; N is passed to the sim (`--questions-per-student`) |
| Arrival | Closed loop: each student asks again as soon as an answer ends |
| Questions | The same 50 questions as the MTP agreement check, cycled so no student sits idle |
| Context | As retrieved for each question |
| Reasoning level | The configuration's own, so each server launch runs four ramps |
| Sampling | Temperature 0 and prefix caching off, as in the evals |

Frontier picks get two more ramps: open-loop arrivals at fixed request rates, for bursts, and 2k- and 8k-token contexts.

A step fails when any of these happens:

- p90 time to the full answer passes the latency target.
- vLLM preempts a request because the KV cache is full.
- A request errors or times out.

After the first failing step, a binary search between the last passing count and the failing one finds the breaking point to within one student.

The ramp also ends when doubling the students raises total output tok/s by less than 5%. The server is saturated, so more students would only wait longer, but this is not a failure: the step still counts if it passed the three rules above, and no binary search follows.

Each step records p50 and p90 time to first token, to first answer token and to the full answer; total and per-student tok/s; KV cache use and preemptions; MTP acceptance; and errors. A configuration's max students is the largest count that passed. It goes into frontier.csv with the rule that ended the ramp, and the capacity chart plots eval score against it.

## Phases and gates

&#91;embedded content: roadmap · 6 phases, 4 gates\]

Phase 2 waits for the real evals, and Phase 3 waits for training data. The two can run in parallel, so Phases 0 to 4 take under a day of four-node use after both arrive.

Phase 5 trains the Ornith-9B push checkpoints once Phase 3 is done, beside Phase 4. Their evals wait until Phase 4 picks the 9B's best format, and each checkpoint must pass the QLoRA gate first. Phase 5 adds about 20 node-hours of evals (about 1 per 9B launch) on top of its training.

Phases 2, 4 and 5 run the stress ramps in the same server launches as their evals. The node-hours leave the ramps out.

## Licenses

| Model | License | Course use | Our checkpoints (QLoRA, NVFP4, push) | Training on its outputs |
| --- | --- | --- | --- | --- |
| Swift-1.5-Qwen3.8-27B | Swift Open License v1.0 from UkisAI, over Qwen3.8-27B's Apache 2.0 | Yes if non-commercial; commercial use only for organizations under US$1M yearly revenue | Allowed; the license's terms carry over to them | Not restricted, but see below |
| Swift-1.5-Ornith-9B | Apache 2.0 for UkisAI's weights, over Ornith-1.5-9B's MIT; downloads are gated behind sharing contact details | Yes | Allowed | Not restricted |
| Qwen3.6-35B-A3B NVFP4 (NVIDIA) | Apache 2.0, Qwen's own license | Yes | None built | Not restricted |

Only the 27B's license needs a decision. It follows Apache 2.0 but limits Commercial Use, defined as use "for direct or indirect commercial advantage or monetary compensation", to organizations with under US$1M in yearly revenue. Non-commercial use is licensed whatever the revenue. A university is far over the threshold, so the tutor has to count as non-commercial:

- A free tutor for enrolled students reads as non-commercial, but tuition could make "indirect monetary compensation" arguable.
- If the use is commercial, UkisAI sells a separate Swift Enterprise License.
- 9B-distil and 9B-max train on the 27B's traces. The license says nothing about outputs, but if a model trained on them counts as a Derivative Work, the commercial limit carries over to those two checkpoints.

None of the three licenses asks anything of internal use or of serving answers to students. Their conditions apply only if we share checkpoints: include the LICENSE, NOTICE and Apache 2.0 files, and mark the files we changed. A breach ends the Swift license at once, and every checkpoint built from the 27B must then be deleted.

Checked on 2026-10-14 against the Hugging Face model cards and license files. Ornith-9B's LICENSE and NOTICE files sit behind its access gate and were not read; its card states the licenses above. This is a reading of the text, not legal advice.

## Open questions

- [ ] How many eval questions are there, and how are they graded: exact match, numeric tolerance or a rubric? Do any need the optional LLM judge, and which model would judge? This sets the cost estimate and the accuracy tie band.
- [ ] Where does the QLoRA training data come from, and who checks that it does not overlap the evals?
- [ ] What latency target picks the deployed point, for example p90 under 30 s at 8 students? The same target decides when a stress-ramp step fails.
- [ ] Is 8 students the right reference load, or should the frontier use the expected peak? The stress ramp finds each configuration's limit either way.
- [ ] How should best-of-3 and tool configurations count in the stress ramp, for example 3 requests per best-of-3 student and time spent in MCP servers? Decide once the MCP servers are added.
- [ ] Can the sweep use four GB10 nodes for about a day, leaving one free for the team?
- [ ] Does the tutor count as non-commercial use under the 27B's Swift Open License, and is 9B-distil a Derivative Work of the 27B? Ask the university's legal office, or UkisAI for a written answer (see Licenses).
