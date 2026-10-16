# sweep/tools: tools through MCP

The `.tools` serving option lets the model call tools. Every tool is reached through an MCP
server behind one interface (`MCPToolbox`), so adding or swapping a tool means editing
`servers.json` only; the harness, grader and run rules do not change.

| File | What it is |
| --- | --- |
| `servers.json` | The MCP servers to start (name, command, args, env). The tool list sent to the model is built from it. |
| `calculator_server.py` | MCP server `calculator`, tool `calculate` |
| `sympy_server.py`, `sandbox.py` | MCP server `python_sympy`, tool `run_python` (sandboxed fork-server) |
| `mcp_client.py` | `MCPToolbox`: starts the servers, converts schemas to OpenAI `tools`, routes and logs calls |
| `loop.py` | `run_with_tools(...)`: the streaming tool loop that returns one record |
| `_mcp_compat.py` | mcp 1.x / 2.x differences (rowdy's venv has mcp 2.2.0) |
| `tests/` | unit tests (no GPU) |
| `e2e_run.py`, `e2e.sbatch`, `e2e_questions.jsonl` | end-to-end check on a GB10 node |

## vLLM flags (for `sweep/serve.py` / `registry.py`)

For Swift-1.5-Ornith-9B (Qwen3.5 architecture):

```
--reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder
```

- No `--chat-template`: the model's own `chat_template.jinja` already renders `tools`, assistant
  `tool_calls` and `tool` results. Its tool-call format is Qwen3-Coder XML
  (`<tool_call><function=NAME><parameter=ARG>value</parameter></function></tool_call>`).
- `qwen3_coder` and `qwen3_xml` are two registry names for the same class in vLLM 0.30
  (`vllm/tool_parsers/__init__.py` maps both to `Qwen3EngineToolParser`), so the model card's
  `qwen3_xml` and our `qwen3_coder` behave the same. The e2e run below launched both and compared.
- Reasoning and tool parsing combine correctly in vLLM 0.30: `--reasoning-parser qwen3` and
  `--tool-call-parser qwen3_coder` are the two adapters of one parser engine
  (`vllm/parser/qwen3.py: Qwen3Parser`), which also treats `<tool_call>` as an implicit end of
  thinking. Verified with thinking on in the e2e run.
- vLLM accepts `reasoning` on assistant messages (interleaved thinking); the loop sends each
  tool round's reasoning back, which the template renders inside `<think>` for that turn.
- `thinking_token_budget` passes through `extra_body` unchanged and applies per request, i.e.
  per round of the loop.

## How the harness calls it

```python
from openai import AsyncOpenAI
from sweep.tools import MCPToolbox, run_with_tools

async with MCPToolbox() as toolbox:        # once per eval run, in the task that closes it
    # ... for each question (any concurrency; one toolbox serves all requests):
    rec = await run_with_tools(client, served_model_name, item["messages"], extra_body, toolbox,
                               max_tokens=cap_tokens, temperature=0.0, seed=0)
    record.update(rec)                     # answer_text, tool_calls, tool_time_s, timing, ...
```

Signature (stable):
`async run_with_tools(client, model, messages, extra_body, session, max_rounds=6, *, max_tokens=4096, temperature=0.0, seed=None, tool_choice="auto") -> dict`

- `max_tokens` is the completion budget for the whole question; each round gets what is left.
- `extra_body` is passed unchanged to every round (thinking switch, budget, effort).
- `session=None` runs the same loop with no tools (one round), useful for like-for-like timing.
- Warm-up: run one warm-up question through `run_with_tools` per concurrent student, as for
  other configurations; the first tool calls also warm the servers.

Returned fields (CONTRACTS record names):

| Field | Meaning |
| --- | --- |
| `answer_text` | content of the final round (the round without tool calls) |
| `reasoning_text` | thinking of all rounds, joined by a blank line |
| `tool_calls` | `[{tool, args, rtt_s, ok, result}]` in call order; `result` is the tool's text (first 2000 chars) |
| `tool_time_s` | wall time spent in tool calls (calls within one round run concurrently) |
| `ttft_s` | first streamed token of any kind in round 1 |
| `ttfa_s` | first content token of the final round |
| `total_s` | start to end of the loop; tool time is included |
| `reasoning_tokens`, `answer_tokens` | summed over rounds from vLLM usage; answer tokens include tool-call tokens |
| `finish_reason` | final round's reason, or `length` (budget used up), `max_rounds`, `error` |
| `hit_cap` | `finish_reason == "length"` |
| `error` | `"Type: message"` if a request failed, else `None` (the partial record is still returned) |
| extras | `n_rounds`, `prompt_tokens` (summed prefill), `rounds` (per-round summary), `unparsed_tool_markup` (tool-call text left in the answer, i.e. a parser miss) |

## The tools (as the model sees them)

- `calculate(expression: string)`: arithmetic parsed with an `ast` whitelist (no `eval`):
  `+ - * / // % **` (`^` is power), scientific notation, complex numbers with `j`, `pi`, `e`,
  sqrt/exp/ln/log10/log2/log(x, b), trig and hyperbolic functions, degrees/radians, abs, round,
  floor, ceil, min, max, hypot, factorial, `parallel(R1, R2, ...)`, real/imag/conj, `phase_deg`,
  `rect(mag, angle_deg)`, and `name = expr` lines. Numbers are floats; results are printed to 12
  significant digits; complex results also give magnitude and angle.
- `run_python(code: string)`: a SymPy snippet (`from sympy import *` and `import math` done; numpy
  available). Prints the output, or the value of a final expression. Limits per call: 10 s CPU
  and wall time, +1024 MB memory over the warm process, no file writes (RLIMIT_FSIZE=0), no new
  processes or threads (RLIMIT_NPROC=0), an audit hook that blocks sockets, subprocesses,
  exec/fork/kill, ctypes and file changes, whitelisted builtins and imports, no dunder access.
  A warm SymPy process forks a child per call, so a call costs milliseconds, not the 0.5 s
  SymPy import.

Errors come back as a normal tool result with `ok=False` and an `Error: ...` text the model can
read and fix; they never raise in the harness.

## Determinism

Same call, same result: the calculator is pure; the sandbox runs every snippet in a fresh child
of the same warm process, with `PYTHONHASHSEED=0`, seeded `random`/sympy/numpy RNGs, single
BLAS thread, and memory addresses masked in the output. The tool list is identical for every
tool configuration (server order from `servers.json`, then each server's tool order).

## Adding or swapping a tool

Add an entry to `servers.json`:

```json
{"name": "units", "command": "python", "args": ["-m", "my.units_server"], "env": {}}
```

`command: "python"` means the harness's own interpreter; `cwd` defaults to the repo root; set
`"enabled": false` to drop a server. Any stdio MCP server works (tool names must be unique).
Changing the tool list changes the prompt, so it makes a new tool configuration.

## Tests

On rowdy's login node (no GPU; pytest is not in the venv, the tests are plain unittest):

```
./ctr python -m unittest discover -s sweep/tools/tests -t .
```

(`./ctr python -m pytest sweep/tools` also works once pytest is installed.)

Result: 28/28 OK on rowdy's login node. On macOS
(`uv run --no-project --with mcp --with sympy python -m unittest discover -s sweep/tools/tests -t .`)
20/28 pass; the 8 failures are all `python_sympy` sandbox calls, because the sandbox reads
`/proc/self/statm` to set its memory limit and that file exists only on Linux. Without `--with mcp`
the 5 client tests error on `import mcp`.

## End-to-end check (GB10)

`sbatch sweep/tools/e2e.sbatch` (about 1 to 1.5 node-hours). Results land in
`sweep/tools/e2e_results/<job>/`. See "E2E results" below.

## Stress ramp: how tool configurations count

Count one student as one question run through the whole tool loop, closed loop: the student's
next question starts when the loop returns. So a tool student issues its rounds back to back,
and the time it spends waiting on MCP servers is part of its question latency (the latency rule
applies to `total_s` as recorded) but adds no GPU load. Use one shared `MCPToolbox` per ramp
process (the sandbox runs up to 16 snippets at once; more queue), and report tool calls per question and
tool time beside each step so a step that fails because of tool time is visible.

## E2E results

Ornith-9B bf16 (`ornith9b-bf16-base`), MTP off, served by `sweep/serve_lib.sh` with the flags
above (`--tool-call-parser qwen3_coder`, `--reasoning-parser qwen3`). Both MCP servers from
`servers.json` were offered: `calculator` and `python_sympy`. 8 arithmetic-heavy ECE questions
(`e2e_questions.jsonl`), temperature 0, seed 0, numeric grading at 1 %, at most 6 rounds.
Job 837 (node c001, 19.6 min), records in `e2e_results/837/` on rowdy (not synced into this
checkout; `e2e_results/logs/` is empty here):

| Pass | Accuracy | Tool calls / q | Time in tools / q | Rounds / q | Thinking tok | total_s p50 | ttfa_s p50 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| tools, thinking off, conc 1 (run 1) | 8/8 | 1.25 | 9 ms | 2.25 | 0 | 27.1 | 7.6 |
| tools, thinking off, conc 1 (run 2) | 8/8 | 1.25 | 10 ms | 2.25 | 0 | 27.0 | 7.6 |
| no tools, thinking off, conc 1 | 8/8 | 0 | 0 | 1 | 0 | 26.0 | 0.2 |
| tools, thinking on (budget 2048), conc 8 | 8/8 | 0.88 | 5 ms | 1.88 | 299 | 47.3 | 26.4 |
| no tools, thinking on (budget 2048), conc 8 | 8/8 | 0 | 0 | 1 | 558 | 58.8 | 33.6 |

- Determinism: runs 1 and 2 (same server) gave identical answers and identical tool logs
  (tool, args, ok, result) on 8/8 questions.
- Only `calculate` was used; the model writes multi-line programs
  (`tau = 4700*22e-6; t = tau*ln(4); t*1000`). No tool errors, no tool-call markup left unparsed,
  no capped answers. Tool time is about 0.03 % of latency; the cost of tools is the extra round.
- With thinking on, tools roughly halved thinking (299 vs 558 tokens) and cut p50 latency by
  20 %. Every tool round streamed thinking first (63 to 445 tokens), then a tool call that vLLM
  parsed into `tool_calls`, and the next round thought again before answering; no `<think>` or
  tool-call text leaked into answers. So the reasoning and tool parsers combine correctly. `thinking_token_budget` was accepted with only
  `--reasoning-parser qwen3` (no `--reasoning-config`).
- Accuracy: these 8 questions are easy enough that the model also gets them right without
  tools (one no-tools answer, 1025 Hz for 1026.14 Hz, was a small arithmetic slip inside the
  tolerance). The real eval set has to show any accuracy gain.
- `ttfa_s` counts from the request to the first token of the final round, so with tools it
  includes the tool round (7.6 s vs 0.2 s with thinking off). The intermediate round's text
  ("Let me compute ...") is not counted as answer.
- Parser names: job 842 served with `--tool-call-parser qwen3_xml` on node c002: 8/8 accuracy,
  1.25 calls/q, no unparsed markup, i.e. it behaves the same as `qwen3_coder`. Its answers
  matched job 837's on 4/8 questions only; the differences are near-tie token choices in the
  prose (`\tau \ln 4` vs `\tau\ln 4`), i.e. temperature 0 is reproducible within one server
  launch but not guaranteed across launches/nodes. Job 848 (`MODE=pair`: `qwen3_coder` then
  `qwen3_xml` relaunched on the same node, compared in
  `e2e_results/848/compare_qwen3_coder_qwen3_xml.json`) was submitted; its result is not in the
  repo yet (job 847, the first try, was cancelled because c002 was busy).
- Relaunching vLLM in the same job right after stopping it failed the startup memory check
  (62.7 GiB free < 0.85 x 124 GiB): GB10 unified memory comes back slowly. `e2e.sbatch` now waits
  for MemAvailable >= 108 GiB first (`wait_mem_free`); the harness needs the same if it
  relaunches inside one job.

Reproduce (from the repo root on rowdy; records and `compare_*.json` / `report.jsonl` land in
`sweep/tools/e2e_results/<job>/`, the Slurm log in `e2e_results/logs/<job name>-<job>.out`):

```
sbatch sweep/tools/e2e.sbatch                                   # full: the 5 passes above + qwen3_xml relaunch
MODE=parser REF=sweep/tools/e2e_results/837/tools_off_r1.jsonl \
  sbatch -t 00:30:00 sweep/tools/e2e.sbatch                     # qwen3_xml launch only, compared with REF (job 842)
MODE=pair sbatch -t 00:40:00 sweep/tools/e2e.sbatch             # coder then xml on one node (job 848)
```

One pass by hand against a running server:
`./ctr python -m sweep.tools.e2e_run run --base-url $SWEEP_BASE_URL --model ornith9b-bf16-base --mode tools --thinking off --conc 1 --out x.jsonl`,
then `e2e_run compare a.jsonl b.jsonl` and `e2e_run report *.jsonl`.
