# QLoRA demo overview

| Base model | Load | Train time | Peak CUDA alloc / reserved | Adapter | Strict format (before → after) | No-leak | Lab-fact recall | Mean words | Details |
|---|---|---|---|---|---|---|---|---|---|
| `google/gemma-4-31B-it` | 44.5 s | 22.4 min | 26.64 / 28.39 GB | 467.1 MB | 0% → 100% | 100% → 100% | 6% → 83% | 178 → 73 | [31b/summary.md](31b/summary.md) |
| `google/gemma-4-E2B-it` | 12.3 s | 3.0 min | 14.3 / 15.58 GB | 92.2 MB | 0% → 100% | 100% → 100% | 2% → 75% | 242 → 72 | [e2b/summary.md](e2b/summary.md) |
