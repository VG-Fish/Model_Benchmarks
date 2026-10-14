#!/bin/bash
# Submit the full Task 1 model sweep as four chains of GB10 jobs (4 of the 5 nodes, so one stays
# free for the rest of the team). afterany: a failed model does not block the next one in its chain.
# Chains are balanced by expected runtime: bf16 27-31B dense models decode at ~4-5 tok/s on GB10, and
# the MoE jobs get extra time for the one-time FlashInfer kernel build (see serve_loadgen.sbatch).
set -euo pipefail
cd "$(dirname "$0")"

chain() {
  local dep="" id
  while (( $# )); do
    local key=$1 t=$2; shift 2
    id=$(sbatch --parsable -J "lg-$key" -t "$t" ${dep:+--dependency=afterany:$dep} serve_loadgen.sbatch "$key" full)
    echo "$key -> job $id (limit $t${dep:+, after $dep})"
    dep=$id
  done
}

chain gemma4-31b 03:00:00
chain swift15-qwen38-27b 03:00:00
chain qwen35-9b 01:30:00  qwen38-27b-fp8 02:00:00  gemma4-31b-qat 02:00:00
chain swift-ornith-9b 01:30:00  gemma4-26b-a4b 01:45:00  qwen36-35b-a3b-fp8 01:45:00
