# loadgen: Task 1 shared benchmark client

One client for every OpenAI-compatible endpoint (vLLM, TensorRT-LLM `trtllm-serve`), one CSV format, one report. Model sweep results for rowdy's GB10 nodes are in `results/summary.md`.

| File | What it does |
| --- | --- |
| `loadgen.py` | The client. Closed loop (fixed concurrency), open loop (Poisson arrivals), or both in one run. Writes one row per request. |
| `serve_loadgen.sbatch` | Starts one model with vLLM on a GB10 node, runs the matrix and a thinking-on probe, and records memory and scheduler state. |
| `submit_all.sh` | Submits the whole model sweep as four job chains (four of the five GB10 nodes). |
| `collect_meta.py` | Turns a run directory into `results/meta_<key>.json`: startup time, weights, KV cache, memory footprint, and queue peaks. |
| `report.py` | Merges every `results_*.csv`, `thinking_*.csv` and `meta_*.json` into `results/summary.md` and `results/cells.csv`. |
| `download_models.sh` | Downloads the sweep models into the shared HF cache, run on the login node. |

## Running it against any endpoint

```bash
# vLLM or trtllm-serve already listening on :8000
python loadgen.py --base-url http://localhost:8000/v1 --engine trtllm \
    --mode both --per-cell 20 --rate-frac 0.5 1 1.5 2 --arrivals 25 \
    --thinking off --ignore-eos --max-tokens 128
python report.py --dir results
```

This is the exact workload the vLLM sweep used, so its rows line up with the vLLM ones. For each of 2k, 4k and 8k prompt tokens it runs:
- **Closed loop** at concurrency 1, 4 and 8, with 20 requests in each cell (180 total).
- **Open loop** at four Poisson arrival rates, with 25 arrivals each (300 total). The rates are 0.5x, 1x, 1.5x and 2x the requests per second the model sustained at concurrency 8.

That is 480 measured requests, plus 2 warm-up requests that are not recorded.

## Choices that keep models comparable

- **Every prompt is unique.** Lab-manual excerpts are shuffled for each request, so prefix caching can't make TTFT look better than a real RAG request would get. The server also runs with `--no-enable-prefix-caching`.
- **Context length is counted in each model's own tokens.** The client calibrates against vLLM's `/tokenize`, so `ctx8k` is about 8,192 prompt tokens for Gemma and Qwen alike. If an endpoint has no `/tokenize`, it falls back to 4 characters per token.
- **Thinking is off for the matrix, and every answer is exactly 128 tokens** (`--ignore-eos`). Latency then reflects the engine and model, not how talkative a model is. A separate thinking-on probe measures what reasoning costs in tokens and student waiting time: 6 questions, 2k context, natural length, 4096-token cap.
- **Token counts come from the server** (`stream_options.include_usage`). Thinking tokens are counted apart from answer tokens using vLLM's reasoning parser.
- **Rows are written as they finish**, so a Slurm timeout keeps every finished request. `--deadline-epoch` skips cells that would start too late.

## CSV columns

The first 12 are the agreed shared format and the rest are appended, so older readers still work:

`run_id, engine, mode, workload, target_conc, arrival_rate, ctx_tokens_est, ttft_s, total_s, out_tokens, decode_tok_s, error`, then `model, thinking, max_tokens, prompt_tokens, ttfa_s, reasoning_tokens, tpot_ms, finish_reason, rate_frac, t_send_epoch`.

- `ttft_s` is the first token of any kind.
- `ttfa_s` is the first answer token, which is what a student waits for when the reasoning is hidden.
- `decode_tok_s` is `(out_tokens - 1) / (total_s - ttft_s)`.

## Running the vLLM sweep on rowdy

```bash
cd ~/AI_ECE_Tutor/Model_Benchmarks/loadgen
sbatch -J lg-smoke -t 00:40:00 serve_loadgen.sbatch qwen35-9b smoke   # about 9 min pipeline check
./submit_all.sh                                                       # full sweep
```

Model keys are defined in `serve_loadgen.sbatch`. Gemma 4 bf16 checkpoints load from resharded copies (at most 4 GiB per shard) in `~/.cache/task4_reshard/`, made with `quant_qlora/quant_compare/reshard.py`. See GB10 workaround C in `quant_qlora/quant_compare/deployment_note.md`.

Every model gets the same server flags apart from its path and reasoning parser:
- `--max-model-len 12288`
- `--kv-cache-memory-bytes 32G`
- `--language-model-only`
- `--no-enable-prefix-caching`
- the GB10 workarounds from the deployment note

`swift-ornith-9b` is gated on Hugging Face and needs `HF_TOKEN` (kept in `Model_Benchmarks/.env`, which is gitignored) only when downloading.
