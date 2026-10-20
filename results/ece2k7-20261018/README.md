# Rowdy ECE 2k7 model evaluation

The stored-model evaluation is **complete**. All **19 stored model/adapter variants** completed the 72-question thinking-off evaluation, and all five available sweep checkpoints have full results at every reasoning level. All **80 MTP agreement checks and 80 capacity ramps** are verified, all **20 depth selections** are final, and both three-seed sampling confirmations passed coverage validation. Results and limitations are in [RESULTS.md](RESULTS.md).

The [measured-results summary](BENCHMARK_SUMMARY.md) compares the leading baselines, three-seed confirmations, and context stress results. Remote finalization completed at **2026-10-19 20:20 UTC**; local collection and verification finished at **20:22 UTC**.

## Results

- [All full-evaluation scores](scores.csv), with record directories and actual runtime details.
- [Model-card sampling confirmations](confirmation_scores.csv), three seeds per selected frontier point.
- [Core frontier](core/frontier.csv), [MTP qualification](core/mtp_best.json), [greedy charts](core/charts/) and [confirmation charts](core/confirmation_charts/).
- [Final baseline/card validation](completion_validation.json), which verifies question, seed, grade and supplemental-workload coverage for the completed picks.
- [MTP grid validation](mtp_grid_validation.json): all 80 agreement checks, 80 capacity ramps and 20 strict depth selections verified; zero missing cells or integrity errors.
- [Local collection status](collector_status.json) and [local completion verification](local_completion_verification.json), both finished successfully.
- [Pinned checkpoint inventory](inventory_validated.json), [Gemma results](gemma_results.json) and [sampling provenance](sampling_provenance.json).
- [Software verification](verification_evidence.json): 630 regression tests passed, including the MTP grid, finalizer and download collector completion guards.

## Inputs and measurement

Eval: `evals/ece2k7.jsonl`, 72 original questions across 12 lab topics (48 numeric, 24 multiple choice), rule grading without an LLM judge. SHA256: `4dc95ae12b845aff3f182f82ef1aaab5de44de97763cf6bedd0bd1bbdd5f4898`.

Full evaluations use eight concurrent students, prefix caching disabled, separate warmups and natural answer endings. Greedy grid runs use temperature zero. The baseline answer limit is 2,048 tokens; enabled reasoning has a 4,096-token thinking cap. Budget-controlled models use their own fresh 30-question pilots. Agreement checks and closed-loop capacity ramps use the same first 50 questions. Each ramp step has two measured questions per student. The latency target is the plan's provisional 30 seconds p90.

A speculative depth qualifies only if every greedy answer exactly matches MTP zero. Rejected depths retain their measurements and remain outside the ranked frontiers. Qualified latency-frontier points receive model-card sampling at three seeds plus open-loop and 2k/8k-context stress workloads.

## Scope

This run evaluates existing stored models. The plan's unbuilt training, push and custom quantization checkpoints are absent; it does not claim the original 144-configuration training grid is complete. Weight-identical resharded copies count once, and draft-only models are dependencies.

The Ornith smoke adapter is a diagnostic baseline without the four-level training gate. Supplemental Gemma adapters, reference Qwen/Swift models, Nemotron's nightly/B12X runtime and llama.cpp GGUF results remain outside the core frontier. GGUF uses a different KV allocation, so its capacity and memory comparisons are disabled. The E2B adapter's repetitive capped answer is retained as an incorrect result.

The isolated source snapshot is `/scratch/rowdy/gopal21/gb10_sweep/evals/ece2k7-20261018/source`; original remote source, model checkpoints and adapters are preserved. No new model training or quantization was performed.

## Recovery

The durable `run_core.py` lane controllers reuse persisted Slurm job IDs when resumed. `finalize.py` confirms selected points, verifies artifacts, and generates reports. Its process lock and persisted submission intents prevent duplicate confirmation submissions after interruption. No running/pending lane exceeds one job, and the user job count stays below five so one GB10 node remains free.
