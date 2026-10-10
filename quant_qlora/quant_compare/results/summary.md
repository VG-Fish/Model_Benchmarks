# Quantization comparison: `google/gemma-4-E2B-it` vs `google/gemma-4-E2B-it`

Hardware: 1x NVIDIA GB10 (sm_121, 128 GB unified LPDDR5X, ~273 GB/s), nodes c000.rowdy.rcac.purdue.edu / c000.rowdy.rcac.purdue.edu; vLLM 0.30.0 in the team container; Slurm jobs 681 (smoke) and 681 (smoke).

Eval set: `eval_set.jsonl`, 24 prompts (concept 5, numeric 6, troubleshooting 5, code 5, long_context 3). Generation identical for both: same chat template (byte-identical in both checkpoints), greedy (temperature 0, top_p 1, seed 0), max_tokens 512, max-model-len 8192, thinking off.

## Headline comparison

| metric | smoke (bf16) | smoke (QAT W4A16) | smoke/smoke |
|---|---|---|---|
| checkpoint on disk, safetensors (GB) | n/a | n/a | n/a |
| cold startup, launch -> /health OK (s) | 315.1 | 315.1 | 1.00x |
|   of which weight loading (s, vLLM log) | 19.8 | 19.8 | 1.00x |
| weights in memory (GiB, vLLM 'Model loading took') | 8.84 | 8.84 | 1.00x |
| KV cache allocated (GiB, fixed by --kv-cache-memory-bytes) | 16.00 | 16.00 |  |
| KV cache capacity (tokens, vLLM log) | 1,311,035 | 1,311,035 | 1.00x |
| footprint when ready (GiB, node MemAvailable drop) | 35.66 | 35.66 | 1.00x |
| peak footprint, whole run (GiB, node MemAvailable drop) | 37.28 | 37.28 | 1.00x |
| GPU memory of vLLM process when ready (GiB, nvidia-smi compute-apps) | 26.05 | 26.05 | 1.00x |
| cudaMemGetInfo free-memory drop, before -> ready (GiB; counts page cache) | 46.40 | 46.40 | 1.00x |
| TTFT median (s), concurrency 1 | 0.053 | 0.053 | 1.00x |
| TTFT p90 (s) | 0.053 | 0.053 | 1.00x |
| end-to-end latency median (s) | 8.2 | 8.2 | 1.00x |
| end-to-end latency p90 (s) | 9.5 | 9.5 | 1.00x |
| decode tok/s median, concurrency 1 | 42.50 | 42.50 | 1.00x |
| decode tok/s p90 | 42.68 | 42.68 | 1.00x |
| output tokens, mean per answer | 301 | 301 | 1.00x |
| aggregate output tok/s at concurrency 1 | 42.4 | 42.4 | 1.00x |
| aggregate output tok/s at concurrency 4 | 148.3 | 148.3 | 1.00x |
| auto-check accuracy | 5/24 | 5/24 | |
| answers identical to baseline (exact, whitespace-normalised) | | 24/24 | |
| word-level similarity to baseline (difflib ratio, mean / median) | | 1.00 / 1.00 | |
| identical leading words before first divergence (mean fraction) | | 0.25 | |
| check outcome agreement (both pass / only smoke / only smoke / neither) | | 5 / 0 / 0 / 19 | |

## Per category (sequential, concurrency 1)

| category | n | TTFT med/p90 (s) smoke | TTFT med/p90 (s) smoke | e2e med/p90 (s) smoke | e2e med/p90 (s) smoke | decode tok/s med smoke | decode tok/s med smoke | accuracy smoke | accuracy smoke | mean similarity |
|---|---|---|---|---|---|---|---|---|---|---|
| concept | 5 | 0.052 / 0.053 | 0.052 / 0.053 | 8.5 / 9.5 | 8.5 / 9.5 | 42.52 | 42.52 | 5/5 | 5/5 | 1.00 |
| numeric | 6 | 0.053 / 0.053 | 0.053 / 0.053 | 0.7 / 0.7 | 0.7 / 0.7 | 42.32 | 42.32 | 0/6 | 0/6 | 1.00 |
| troubleshooting | 5 | n/a / n/a | n/a / n/a | n/a / n/a | n/a / n/a | n/a | n/a | 0/5 | 0/5 | 1.00 |
| code | 5 | n/a / n/a | n/a / n/a | n/a / n/a | n/a / n/a | n/a | n/a | 0/5 | 0/5 | 1.00 |
| long_context | 3 | n/a / n/a | n/a / n/a | n/a / n/a | n/a / n/a | n/a | n/a | 0/3 | 0/3 | 1.00 |

Answers that hit the 512-token cap: smoke 0, smoke 0. p90 over 3-6 items per category is close to the max; treat it as indicative.

## Concurrency check (same 24 prompts, N requests in flight)

| concurrency | smoke agg out tok/s | smoke agg out tok/s | smoke req/s | smoke req/s | smoke median TTFT (s) | smoke median TTFT (s) | smoke median per-request decode tok/s | smoke median per-request decode tok/s | smoke wall (s) | smoke wall (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 42.4 | 42.4 | 0.141 | 0.141 | 0.053 | 0.053 | 42.50 | 42.50 | 43 | 43 |
| 4 | 148.3 | 148.3 | 0.567 | 0.567 | 0.077 | 0.077 | 48.80 | 48.80 | 11 | 11 |

smoke: 1/6 answers at concurrency 4 are identical to its own concurrency-1 answers (greedy decoding is not batch-invariant).

smoke: 1/6 answers at concurrency 4 are identical to its own concurrency-1 answers (greedy decoding is not batch-invariant).

## Memory detail and how it was measured

GB10 has no separate VRAM: CPU and GPU share 128 GB of LPDDR5X and `nvidia-smi` reports device memory as `[N/A]`. Each number below comes from a named source:

| quantity (GiB unless noted) | smoke | smoke | source |
|---|---|---|---|
| weights | 8.84 | 8.84 | vLLM log `Model loading took X GiB` (torch allocation for the weights after load) |
| KV cache allocated | 16.00 | 16.00 | vLLM log `reserved X GiB memory for KV Cache` (we pin it with `--kv-cache-memory-bytes 16G`) |
| KV cache capacity (tokens) | 1,311,035.00 | 1,311,035.00 | vLLM log `GPU KV cache size: N tokens` |
| max concurrent 8192-token requests | 160.04 | 160.04 | vLLM log `Maximum concurrency for 8,192 tokens per request` |
| CUDA graph pool | -0.09 | -0.09 | vLLM log `Graph capturing finished in .. took X GiB` |
| free memory seen by vLLM at engine start | 113.67 | 113.67 | vLLM log `Initial free memory` |
| cudaMemGetInfo free drop, before -> ready | 46.40 | 46.40 | `torch.cuda.mem_get_info()` from a probe process before launch and after /health OK |
| cudaMemGetInfo free drop, before -> after benchmark | 45.38 | 45.38 | same probe after the client finished |
| node used memory before launch (MemTotal-MemAvailable) | 6.84 | 6.84 | /proc/meminfo, 1 s sampler |
| footprint at ready | 35.66 | 35.66 | sampler: used(ready) - used(idle) |
| peak footprint during startup | 37.28 | 37.28 | sampler max over launch..ready, minus idle |
| peak footprint during benchmark | 35.76 | 35.76 | sampler max over ready..client end, minus idle |
| vLLM processes RSS at ready | 6.37 | 6.37 | psutil RSS summed over this user's vllm processes |
| vLLM processes RSS peak | 13.15 | 13.15 | same |
| page cache peak (reclaimable, excluded from footprint) | 12.94 | 12.94 | /proc/meminfo Cached |
| GPU memory of the vLLM process at ready | 26.05 | 26.05 | `nvidia-smi --query-compute-apps=pid,used_memory` (works per process on GB10, every 5 s) |
| GPU memory of the vLLM process, peak | 26.64 | 26.64 | same |
| torch.compile time (s) | 96.25 | 96.25 | vLLM log |
| CUDA graph capture time (s) | 8.00 | 8.00 | vLLM log |
| engine init: profile + KV + warmup (s) | 221.39 | 221.39 | vLLM log |

nvidia-smi compute-apps raw samples: smoke ['430652, 10008', '430652, 11028', '430652, 14274', '430652, 14316', '430652, 26390'], smoke ['430652, 10008', '430652, 11028', '430652, 14274', '430652, 14316', '430652, 26390']

## Side-by-side samples

Chosen automatically: disagreements on the auto-check first, then the least similar numeric and long-context answers, then the most and least similar overall. Answers are verbatim (clipped at 1400 characters here).

### numeric_01_rc_time_constant (numeric) - both fail the auto-check

**Student:** Pre-lab check: R = 10 kOhm and C = 4.7 uF in series. I calculated the time constant as tau = 4.7 ms. Is that right?

Similarity 1.00, identical first 21 words, exact=True.

**smoke**: FAIL (numeric miss (closest None)), 29 tokens, finish=stop

```text
Let's check that calculation.

What formula are you using to calculate the time constant ($\tau$) for an RC circuit in series?
```

**smoke**: FAIL (numeric miss (closest None)), 29 tokens, finish=stop

```text
Let's check that calculation.

What formula are you using to calculate the time constant ($\tau$) for an RC circuit in series?
```

### long_01_rc_handout_partC (long_context) - long-context item with the lowest similarity

**Student:** [~2k-token lab handout omitted]
> For Part C, which resistor, capacitor and square-wave frequency am I supposed to use, and what time constant should I expect to measure (theoretical, using the nominal values)?

Similarity 1.00, identical first 0 words, exact=True.

**smoke**: n/a, None tokens, finish=None

```text

```

**smoke**: n/a, None tokens, finish=None

```text

```

### concept_01_floating_input (concept) - lowest similarity overall

**Student:** Why does my Arduino digital input read random HIGH/LOW values when nothing is connected to it, and what do pull-up and pull-down resistors do about it?

Similarity 1.00, identical first 239 words, exact=True.

**smoke**: PASS (keywords 3/3), 362 tokens, finish=stop

```text
That's a common observation when dealing with digital inputs!

When nothing is connected to a digital input pin on an Arduino, the input pin is essentially "floating." This means it's not strongly connected to either the $V_{CC}$ (HIGH) or Ground (LOW) reference. In this state, the pin is susceptible to picking up electrical noise from the environment, which causes it to randomly read as HIGH or LOW.

Here is how pull-up and pull-down resistors solve this:

1.  **Pull-up Resistor:**
    *   **What it does:** Connects the input pin to the positive supply voltage ($V_{CC}$, usually 5V).
    *   **Effect:** It "pulls" the input voltage towards HIGH (logic 1) when nothing is actively driving the pin. This makes the input more likely to read HIGH by default.

2.  **Pull-down Resistor:**
    *   **What it does:** Connects the input pin to Ground (GND).
    *   **Effect:** It "pulls" the input voltage towards LOW (logic 0) when nothing is actively driving the pin. This makes the input more likely to read LOW by default.

**Which one should you use?**

*   If you want the input to be **LOW** when nothing is connected, use a **pull-down** resistor.
*   If you want the input to be **HIGH** when nothing is connected, use a **pull-up** resistor.

Do you know which state (HIGH or LOW) you *expect* the pin to be in when nothing is connected? Knowing that will help us decide which resistor co
... [44 more characters; full text in side_by_side.md]
```

**smoke**: PASS (keywords 3/3), 362 tokens, finish=stop

```text
That's a common observation when dealing with digital inputs!

When nothing is connected to a digital input pin on an Arduino, the input pin is essentially "floating." This means it's not strongly connected to either the $V_{CC}$ (HIGH) or Ground (LOW) reference. In this state, the pin is susceptible to picking up electrical noise from the environment, which causes it to randomly read as HIGH or LOW.

Here is how pull-up and pull-down resistors solve this:

1.  **Pull-up Resistor:**
    *   **What it does:** Connects the input pin to the positive supply voltage ($V_{CC}$, usually 5V).
    *   **Effect:** It "pulls" the input voltage towards HIGH (logic 1) when nothing is actively driving the pin. This makes the input more likely to read HIGH by default.

2.  **Pull-down Resistor:**
    *   **What it does:** Connects the input pin to Ground (GND).
    *   **Effect:** It "pulls" the input voltage towards LOW (logic 0) when nothing is actively driving the pin. This makes the input more likely to read LOW by default.

**Which one should you use?**

*   If you want the input to be **LOW** when nothing is connected, use a **pull-down** resistor.
*   If you want the input to be **HIGH** when nothing is connected, use a **pull-up** resistor.

Do you know which state (HIGH or LOW) you *expect* the pin to be in when nothing is connected? Knowing that will help us decide which resistor co
... [44 more characters; full text in side_by_side.md]
```

### long_03_motor_handout_supply (long_context) - highest similarity overall

**Student:** [~2k-token lab handout omitted]
> My motor twitches and the Arduino keeps resetting. Right now I'm powering the motor through the L293D from the Arduino's 5V pin. What does the handout say I should do instead, and what voltage and current limit should I set?

Similarity 1.00, identical first 0 words, exact=True.

**smoke**: n/a, None tokens, finish=None

```text

```

**smoke**: n/a, None tokens, finish=None

```text

```

## Per-item results

| id | smoke check | smoke check | smoke out tok | smoke out tok | smoke e2e s | smoke e2e s | similarity | exact |
|---|---|---|---|---|---|---|---|---|
| concept_01_floating_input | pass | pass | 362 | 362 | 8.5 | 8.5 | 1.00 | yes |
| concept_02_decoupling_cap | pass | pass | 281 | 281 | 6.6 | 6.6 | 1.00 | yes |
| concept_03_probe_10x_ac_coupling | pass | pass | 393 | 393 | 9.3 | 9.3 | 1.00 | yes |
| concept_04_blocking_nonblocking | pass | pass | 334 | 334 | 7.9 | 7.9 | 1.00 | yes |
| concept_05_opamp_golden_rules | pass | pass | 408 | 408 | 9.6 | 9.6 | 1.00 | yes |
| numeric_01_rc_time_constant | FAIL | FAIL | 29 | 29 | 0.7 | 0.7 | 1.00 | yes |
| numeric_02_noninverting_gain | FAIL | FAIL | None | None | n/a | n/a | 1.00 | yes |
| numeric_03_loaded_divider | FAIL | FAIL | None | None | n/a | n/a | 1.00 | yes |
| numeric_04_rc_cutoff | FAIL | FAIL | None | None | n/a | n/a | 1.00 | yes |
| numeric_05_led_resistor | FAIL | FAIL | None | None | n/a | n/a | 1.00 | yes |
| numeric_06_555_astable | FAIL | FAIL | None | None | n/a | n/a | 1.00 | yes |
| trouble_01_led_polarity | FAIL | FAIL | None | None | n/a | n/a | 1.00 | yes |
| trouble_02_breadboard_same_row | FAIL | FAIL | None | None | n/a | n/a | 1.00 | yes |
| trouble_03_opamp_saturated | FAIL | FAIL | None | None | n/a | n/a | 1.00 | yes |
| trouble_04_serial_garbage | FAIL | FAIL | None | None | n/a | n/a | 1.00 | yes |
| trouble_05_fgen_double_amplitude | FAIL | FAIL | None | None | n/a | n/a | 1.00 | yes |
| code_01_assignment_in_if | FAIL | FAIL | None | None | n/a | n/a | 1.00 | yes |
| code_02_volatile_isr | FAIL | FAIL | None | None | n/a | n/a | 1.00 | yes |
| code_03_int_overflow | FAIL | FAIL | None | None | n/a | n/a | 1.00 | yes |
| code_04_verilog_latch | FAIL | FAIL | None | None | n/a | n/a | 1.00 | yes |
| code_05_verilog_blocking_shift | FAIL | FAIL | None | None | n/a | n/a | 1.00 | yes |
| long_01_rc_handout_partC | FAIL | FAIL | None | None | n/a | n/a | 1.00 | yes |
| long_02_fsm_handout_reset_yellow | FAIL | FAIL | None | None | n/a | n/a | 1.00 | yes |
| long_03_motor_handout_supply | FAIL | FAIL | None | None | n/a | n/a | 1.00 | yes |

## Exact serve commands

Run from `~/AI_ECE_Tutor/Model_Benchmarks` with `HF_HUB_OFFLINE=1`, a fresh `VLLM_CACHE_ROOT` (cold compile), on one GB10 via `serve_bench.sbatch`:

smoke:
```bash
HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ./ctr vllm serve google/gemma-4-E2B-it --served-model-name co_ta --host 127.0.0.1 --port 20681 --max-model-len 8192 --language-model-only --kv-cache-memory-bytes 16G --gpu-memory-utilization 0.80 --safetensors-load-strategy eager --no-enable-prefix-caching --default-chat-template-kwargs \{\"enable_thinking\":\ false\} --seed 0
```
smoke:
```bash
HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ./ctr vllm serve google/gemma-4-E2B-it --served-model-name co_ta --host 127.0.0.1 --port 20681 --max-model-len 8192 --language-model-only --kv-cache-memory-bytes 16G --gpu-memory-utilization 0.80 --safetensors-load-strategy eager --no-enable-prefix-caching --default-chat-template-kwargs \{\"enable_thinking\":\ false\} --seed 0
```

Request body (both): `temperature=0, top_p=1, seed=0, max_tokens=512, stream=true, stream_options.include_usage=true, chat_template_kwargs={"enable_thinking": false}`.

## Method notes

- Thinking off: no `<|think|>` token in the system turn; the server default is `--default-chat-template-kwargs '{"enable_thinking": false}'` and every request also sends `chat_template_kwargs.enable_thinking=false`, so the template appends an empty `<|channel>thought\n<channel|>` block and the model answers directly (rendered prompt in `results/prompt_render.json`).
- Text-only: `--language-model-only` sets every multimodal limit to 0, which in vLLM 0.30 also skips building and loading the vision tower.
- Prefix caching is off (`--no-enable-prefix-caching`) so the shared system prompt and the repeated concurrency passes do not hit cache and TTFT reflects real prefill. Production should leave it on (vLLM's default).
- Timing is client-side over a streaming `/v1/chat/completions` connection on the same node (127.0.0.1). TTFT = request sent to first non-empty content chunk; decode tok/s = (completion_tokens-1)/(e2e-TTFT); token counts come from the server's usage block. Two warm-up requests run before measurement.
- Cold startup = `vllm serve` launch to first HTTP 200 from `/health`, including container start, weight load from the NFS-backed HF cache, torch.compile (empty cache) and CUDA-graph capture. The HF files may already be in the node's page cache from an earlier job, so weight-load time is a best case.
- Similarity is difflib's SequenceMatcher ratio over whitespace-split words; it is a coarse measure of how far the greedy outputs drift, not a quality score.
- Auto-checks (`checks.py`): numeric items pass if any number in the answer, after SI-prefix/unit normalisation, is within tolerance of the correct value; keyword items need one match per required group. They are a cheap proxy and can mis-score a good answer that phrases things differently. Read the samples.
