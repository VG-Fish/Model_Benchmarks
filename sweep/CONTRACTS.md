# GB10 Pareto sweep: shared contracts

Every agent building a piece of the sweep follows this file. The plan itself is the "GB10 Pareto Sweep Plan" doc; this file only fixes the interfaces between pieces so they can be built in parallel. Change a contract only through the orchestrator.

## Who owns which files

| Feature | Owns (create/edit only these) |
| --- | --- |
| phase0 (feasibility) | `phase0/` |
| nvfp4 (quantize recipe) | `quant_qlora/nvfp4/` |
| qlora (train + shard merge + gate) | `quant_qlora/qlora/`, `quant_qlora/serving/merge_adapter.py` |
| harness (serve, run, reasoning, pilot, MTP check) | `sweep/` except the files below |
| grader | `sweep/grade.py`, `sweep/judge.py`, `evals/` |
| frontier (analysis + charts) | `sweep/frontier.py`, `sweep/charts.py`, `sweep/tests/test_frontier*.py` |
| tools (MCP) | `sweep/tools/` |
| stress (student workload sim) | `sweep/stress.py`, `sweep/stress.sbatch` |
| nemotron (feasibility of nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB) | `phase0/nemotron/`, `ctr-nightly`, `/scratch/rowdy/gopal21/gb10_sweep/containers/` |
| orchestrator | `sweep/CONTRACTS.md`, `pyproject.toml`, `uv.lock`, `sync_rowdy.sh`, `.gitignore` |

Need a change in a file you don't own, or a new dependency? Say so in your final report (or message `main`). Do not edit `pyproject.toml`/`uv.lock`: the serving venv must keep vllm 0.30.0 and transformers 5.17.0. pytest is in the container's dev group (`./ctr python -m pytest ...`). A tool that needs other versions (ModelOpt, TRL) gets its own venv at `<repo>/.venv-<name>/` (gitignored), built inside the container.

## Running on rowdy

- Edit locally in `~/Desktop/AI_ECE_Tutor/Model_Benchmarks`, then `./sync_rowdy.sh push <paths>`; rowdy's copy is `~/AI_ECE_Tutor/Model_Benchmarks`. Bring results back with `./sync_rowdy.sh pull <paths>`. Never delete or overwrite files outside what you own, on either side.
- Run remote commands with `./rsh '<cmd>'` (one multiplexed SSH connection; plain `ssh` per call can get throttled). The network to rowdy can drop for a minute: retry after a pause instead of failing. `./ctr` binds `/scratch` into the container, so no `APPTAINER_BIND` hacks are needed. Python runs inside the Apptainer container: `./ctr python ...` (login node) or in an sbatch script. Copy the GB10 workarounds and env from `loadgen/serve_loadgen.sbatch` (expandable segments, eager safetensors, <=0.85 util, `HF_HUB_OFFLINE=1`, `MAX_JOBS=6`, per-job `VLLM_CACHE_ROOT`).
- GPU etiquette (5 GB10 nodes; one stays free for the team): `-A mithuna -p gb10 --gres=gpu:1 -c 20`. At most ONE running or pending job per agent. Before every `sbatch`, check `squeue -u gopal21 -h | wc -l`; if it is 4 or more, wait (Monitor/poll every few minutes) instead of submitting. Ask for the shortest time that fits. Prefix job names with your feature tag (`p0-`, `q4-`, `ql-`, `ev-`, `gr-`, `mcp-`, `st-`). `scancel` your own stuck jobs; never touch other jobs.
- GB10 counts page cache as used GPU memory, and vLLM 0.30 refuses to start when free < util x total even with `--kv-cache-memory-bytes` pinned. Before every server start after heavy file I/O (another server, quantize, merge, train), run `./ctr python quant_qlora/nvfp4/dropcache.py <model> [...]` and pass the util it prints on its last line. It keeps a `DROPCACHE_MARGIN_GIB` (default 6) safety margin, because free memory drops a few GiB between its reading and vLLM's own check (job 846 failed with a 2 GiB margin). If vLLM still fails with "less than desired GPU memory utilization", retry once with util − 0.04 (`vllm_start` in `quant_qlora/nvfp4/serve_lib.sh` does this). After stopping a server, wait for GPU memory to come back before starting the next one.
- Big artifacts (checkpoints, adapters, traces over 200 MB) go under `/scratch/rowdy/gopal21/gb10_sweep/`: `ckpts/<ckpt_key>/`, `adapters/`, `calib/`, `traces/`. Never into the repo.
- Downloads: on the login node with `HF_HUB_OFFLINE=0`, into the shared HF cache `~/.cache/huggingface/hub`. `ukisai/Swift-1.5-Ornith-9B` and `ukisai/Swift-1.5-Qwen3.8-27b` (bf16, 1 MTP layer each) are already there.

## Names

- Models: `ornith9b` (ukisai/Swift-1.5-Ornith-9B), `swift27b` (ukisai/Swift-1.5-Qwen3.8-27b), `q36a3b` (nvidia/Qwen3.6-35B-A3B-NVFP4, reference only).
- Checkpoint key: `<model>-<fmt>-<train>`; fmt `bf16|nvfp4`; train `base|qlora|distil|lora64|pref|qad|max`. Examples: `ornith9b-bf16-base` (the HF weights), `swift27b-nvfp4-qlora`, `q36a3b-nvfp4-base`. Extra reference builds add a suffix: `swift27b-nvfp4-base-ukisai`.
- Reasoning level: `off|low|medium|high`. MTP depth `k` in 0..3. Serving options: `tools`, `cap8k`, `bo3`.
- Config id: `<ckpt_key>.<level>.mtp<k>[.<option>]`, e.g. `swift27b-bf16-base.high.mtp2`, `ornith9b-nvfp4-qlora.low.mtp0.tools`.
- Every checkpoint we build is a directory `/scratch/rowdy/gopal21/gb10_sweep/ckpts/<ckpt_key>/` holding HF-format safetensors + config + tokenizer + chat template + `sweep_meta.json`: `{"key","model","fmt","train","source","recipe","mtp_layers","created","notes"}`. The harness discovers checkpoints by scanning that directory; base HF models are listed in `sweep/registry.py`.

## Records

Eval items (grader owns the schema, `evals/README.md`): JSONL, one item per line, `{"id","category","messages":[...system, user with retrieved context inline...],"grading":{"type":"exact|numeric|rubric|judge", ...type fields}}`. The existing `quant_qlora/quant_compare/eval_set.jsonl` (24 items) is the placeholder until the real evals arrive.

One eval run = one directory `results/runs/<config_id>/<kind>-<UTC yyyymmddTHHMMSS>/`, kind `eval|mtpcheck|pilot|smoke`:
- `records.jsonl`, one line per measured question (warm-up requests are never written): `config_id, question_id, kind, level, mechanism (off|effort|budget), budget_tokens, cap_tokens, temperature, seed, concurrency, ttft_s, ttfa_s, total_s, reasoning_tokens, answer_tokens, finish_reason, hit_cap, answer_text, reasoning_text, tool_calls (list of {tool, args, rtt_s, ok}), tool_time_s, n_samples, error`.
- `run_meta.json`: config id parts, checkpoint path, served flags, vllm version, node, start/end, spec-decode counters before/after and `mtp_mean_accept_len`, `serving_mem_gib`, FP4 kernel line from the server log when NVFP4.
- `grades.jsonl` (written by the grader after the run): `question_id, score (0..1), method (exact|numeric|rubric|judge|ungraded), detail`.
- `summary.json` (written by `sweep/summarize_run.py`, harness): per-run aggregates the frontier reads: `eval_score, n, p50/p90 of ttft_s/ttfa_s/total_s, think_mean, think_p90, cap_hit_rate, mtp_mean_accept_len, tool_calls_per_q, tool_time_s_mean, exact_match_vs_mtp0 (mtpcheck runs), serving_mem_gib`.

Stress ramps: `results/stress/<config_id>/<UTC stamp>/steps.csv` (one row per step: `students, passed, fail_rule, p50/p90 ttft/ttfa/total, tok_s_total, tok_s_per_student, kv_usage_max, preemptions, mtp_accept_len, errors`) and `summary.json` `{max_students, end_rule (latency|preempt|error|saturated|max), latency_target_s}`.

Frontier: `results/frontier.csv`, one row per config id, built by `sweep/frontier.py` from the run and stress directories. Columns (`frontier.CSV_COLUMNS`): `config_id, model, ckpt_key, fmt, train, level, mechanism, mtp_k, option, eval_score, n_questions, p90_total_s, p50_total_s, p90_ttft_s, p90_ttfa_s, max_students, stress_end_rule, serving_mem_gib, layer_latency, layer_capacity, layer_memory, think_mean, think_p90, cap_hit_rate, mtp_mean_accept_len, tool_calls_per_q, tool_time_s_mean, exact_match_vs_mtp0, deployed, eval_run, stress_run`.

Scoring rule (grader, summarize_run and frontier all follow it): a grade with `score: null` (ungraded) is left out of every mean and of paired comparisons; a record with no grade, or an unparsable score, counts 0; seeds are averaged per question. Charts: `charts/<chart>_top<k>.png`.

## Module interfaces

- `sweep/reasoning.py` (harness): `request_extras(model: str, level: str, budgets: dict, cap: int = 4096) -> dict` returns the OpenAI `extra_body` for that level (`chat_template_kwargs` for `enable_thinking`/`reasoning_effort`, `thinking_token_budget` for budgets). Budgets live in `results/budgets.json`: `{model: {"p25": int, "median": int, "source_run": str}}`, set once from the untuned model's 30-question pilot.
- `sweep/client.py` (harness): async streaming chat request with loadgen's timing (`loadgen/loadgen.py: one()`), returning one record dict as above.
- `sweep/tools/` (tools): MCP servers plus `async run_with_tools(client, model, messages, extra_body, session) -> dict` that runs the tool loop and returns the final text and the record fields `tool_calls`, `tool_time_s` and timing. The harness calls it when the config has `.tools`.
- Defaults until the open questions are answered: latency target p90 30 s at 8 students, eval set = placeholder, judge off.
- Confirmed by the user (2026-10-15): Pareto ties are p90 latency and serving memory within 5%, max students within 10%, accuracy within the paired-bootstrap band. The deployed config needs p90 strictly under the latency target.

## Working notes

Keep `.agent_notes/<feature>.md` (repo root, not synced, gitignored) up to date as you go: decisions, what works, what is running (job ids), what is left. If your context is compacted, this file is how you pick up again. Keep it short.

Do not commit to git; the orchestrator reviews and commits.
