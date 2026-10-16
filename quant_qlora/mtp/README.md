# Conditional MTP head refresh

The acceptance gate is implemented. MTP refresh training is **not implemented or validated**.
The plan triggers a one-epoch refresh only when a tuned checkpoint's depth-one draft
acceptance drops by **strictly more than 10 percentage points** from its untuned model
in the same weight format. A ten-point drop retains the existing head.

```bash
./ctr python -m quant_qlora.mtp.gate TUNED_RUN BASE_RUN \
  --out results/mtp_refresh_gate.json
```

Exit 0 retains the head, exit 1 requires refresh, and exit 2 means the comparison is
ineligible. The default requires at least 50 paired questions; the four-level training
gate uses `compare_levels(tuned_dirs, base_dirs, min_questions=30)`, where each argument
maps `off`, `low`, `medium`, and `high` to run directories. All four levels must be
eligible. A trigger at any level requires refresh. Reports include `eligible`,
`refresh_required` (`null` when unknown), and `reason`.

Eligible inputs are complete, error-free, temperature-zero, seed-zero, single-sample
depth-one runs at eight students. They must share the eval fingerprint, question/seed
coverage, reasoning settings, format, and serving option. Every measured generation
must finish naturally with `finish_reason=stop`; `length` completions invalidate the
comparison. Acceptance is recomputed from integer counter deltas, not rounded rates.

The existing smoke evidence is recorded in [observed_smoke_gate.json](observed_smoke_gate.json):
untuned acceptance was 1693/2119 (79.8962%), tuned acceptance 1475/1896 (77.7954%), a
2.1008-point drop. This does not indicate the ten-point trigger. It also does not pass
the strict gate: these are six-request legacy smoke captures, with four untuned and
three tuned completions stopped by a length limit. No refresh was run or claimed.

## Verified architecture and current blocker

The existing QLoRA merge verification logs preserve all 15 BF16 `mtp.*` tensors in the
Swift checkpoint. The implementation references below describe the serving graph;
an independently reproducible numeric forward-parity artifact is still needed.
`phase0/make_mtp2.py` copies the built-in layer; it does not train or validate a
differentiable implementation.

The MTP graph separately normalizes the shared embedding and target hidden state,
concatenates embedding first, projects with `mtp.fc`, runs a full-attention decoder
block, and applies `mtp.norm` before the shared output head. Its embedding and output
weights are shared with the target. All Qwen3.5 norms use zero-centered scale weights.
The attention query projection includes an output gate and therefore has twice the
ordinary query width. These details agree with the inspected checkpoint headers.
[vLLM MTP implementation](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/model_executor/models/qwen3_5_mtp.py),
[vLLM gated attention](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/model_executor/models/qwen3_next.py).

For a sequence `x[0:L]`, the depth-one teacher-forced pair is the target's
**final-normalized** `hidden[0:L-2]` with `embed(x[1:L-1])`, predicting `x[2:L]`.
Positions remain those of `x[0:L-2]`; adding one to the positions would disagree with
vLLM's first-pass preparation. Batch boundaries must never be shifted into another
example. This alignment is derived from the unchanged-position, shifted-token
preparation in the installed proposer and the target's final normalization.
[vLLM proposer](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/spec_decode/llm_base_proposer.py),
[vLLM target forward](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/model_executor/models/qwen3_next.py).

Transformers 5.17 provides a differentiable dense full-attention decoder layer with
corresponding projection/norm names, but deliberately excludes `mtp.*` when loading
Qwen3.5. A generic `Trainer` run therefore cannot refresh the head. A new module must
load every MTP tensor explicitly and demonstrate numeric forward parity against the
installed vLLM graph before its gradients or outputs can be trusted.
[Transformers Qwen3.5 implementation](https://github.com/huggingface/transformers/blob/v5.17.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py).

The required parity test and a capture path for the tuned model's own token IDs and
hidden states are absent. NVFP4 adds a further requirement: hidden states must come
from the actual tuned quantized target, or a measured equivalence must justify a
BF16 substitute. A guessed training loop would not establish these properties.

## Refresh artifact contract

A future verified implementation should produce these artifacts under a new output
directory, without modifying the source checkpoint:

* `training_manifest.json`: source checkpoint key/path and content identity, eligible
  gate report, tokenizer/template identity, training-only input fingerprint and eval
  overlap exclusion, capture dtype/format, position convention, framework versions,
  exactly one epoch, optimizer settings, and completed optimizer-step count.
* Training examples: sequence token IDs, the tuned target's final-normalized hidden
  states, original position IDs, assistant/output loss mask, natural-stop status, and
  immutable source-example identity. Separate sequence boundaries and padding masks
  must survive batching. Eval questions never become training examples.
* `mtp_refresh.safetensors`: only the 15 verified built-in `mtp.*` names, with original
  shapes and BF16 storage. The shared embedding, shared output head, vision tower,
  and target backbone remain frozen. The trainable manifest must explicitly list the
  built-in decoder, fusion projection, and MTP norm parameters.
* A shardwise export: replace only those MTP tensors, copy every other tensor byte for
  byte, preserve config/tokenizer/quantization metadata, and regenerate the safetensors
  index and size metadata. Read at most one source shard at once. Record before/after
  checksums proving the backbone and any extra MTP layers were preserved.
* `validation.json`: forward-parity results, a nonzero-gradient check restricted to
  the declared MTP tensors, verified frozen parameters, and repeated natural-EOS
  depth-one acceptance plus the normal strict MTP agreement gate after export.

These are required inputs and acceptance criteria for future work, not claims that
an MTP refresh checkpoint currently exists.
