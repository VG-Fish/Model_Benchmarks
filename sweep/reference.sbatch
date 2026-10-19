#!/bin/bash
#SBATCH -A mithuna
#SBATCH -p gb10
#SBATCH --gres=gpu:1
#SBATCH -c 20
#SBATCH -t 01:00:00
#SBATCH -J ev-reference
#SBATCH -o /home/gopal21/AI_ECE_Tutor/Model_Benchmarks/sweep/logs/%x-%j.out
#
# Reference baseline outside the three-family core registry; all model identity is explicit.
# Submit through sweep/submit.sh with a unique per-agent prefix, after its queue checks.
# Args: MODEL SERVED_NAME MODEL_LABEL FORMAT PARSER [MOE=0]
# Env: SWEEP_ROOT (isolated code snapshot), RESULTS_ROOT, CONC=8, EXTRA_SERVE_ARGS,
#      REQUEST_EXTRAS (verified thinking-off kwargs), EVAL_FILE, ADAPTER_PATH, DIAGNOSTIC_ONLY.
set -uo pipefail
MODEL_PATH=${1:?usage: reference.sbatch MODEL SERVED_NAME MODEL_LABEL FORMAT PARSER [MOE]}
NAME=${2:?missing served name}
LABEL=${3:?missing model label}
FORMAT=${4:?missing weight format}
PARSER=${5:?missing reasoning parser}
MOE=${6:-0}
cd "${SWEEP_ROOT:-/home/gopal21/AI_ECE_Tutor/Model_Benchmarks}" || exit 1
source sweep/serve_lib.sh
sweep_env
SERVER_DIR=${RESULTS_ROOT:-results/ece2k7}/servers/${NAME}.reference-${SLURM_JOB_ID:-$$}
mkdir -p "$SERVER_DIR"
SWEEP_SERVER_DIR=$(cd "$SERVER_DIR" && pwd); export SWEEP_SERVER_DIR
SWEEP_PORT=$(( 20000 + ${SLURM_JOB_ID:-$$} % 20000 )); export SWEEP_PORT
SWEEP_BASE_URL="http://127.0.0.1:$SWEEP_PORT/v1"; export SWEEP_BASE_URL
SWEEP_KEY=$NAME; SWEEP_K=0; SWEEP_TOOLS=0
PROFILE=(--model "$MODEL_PATH" --served-name "$NAME" --model-label "$LABEL" --fmt "$FORMAT" --parser "$PARSER")
ADAPTER_PATH=${ADAPTER_PATH:-${REFERENCE_ADAPTER:-}}
[[ -n "$ADAPTER_PATH" ]] && PROFILE+=(--adapter "$ADAPTER_PATH")
[[ "${DIAGNOSTIC_ONLY:-0}" == 1 ]] && PROFILE+=(--diagnostic-only)
[[ -n "${REQUEST_EXTRAS:-}" ]] && PROFILE+=(--request-extras "$REQUEST_EXTRAS")
sweep_gpu_ready "$MODEL_PATH"
mapfile -t SWEEP_ARGS < <(./ctr python -m sweep.reference_eval "${PROFILE[@]}" --print-serve-args \
  --port "$SWEEP_PORT" --gpu-util "$SWEEP_GPU_UTIL" --extra-serve-args "${EXTRA_SERVE_ARGS:-}")
(( ${#SWEEP_ARGS[@]} > 3 )) || exit 2
printf '%s\n' "${SWEEP_ARGS[@]}" > "$SWEEP_SERVER_DIR/serve_args.txt"
{ printf 'HF_HUB_OFFLINE=1 '; printf '%q ' ./ctr vllm serve "${SWEEP_ARGS[@]}"; echo; } \
  > "$SWEEP_SERVER_DIR/serve_cmd.txt"
trap sweep_serve_stop EXIT
trap 'exit 143' TERM INT
if [[ "$MOE" == 1 ]]; then
  ./ctr python -c 'from flashinfer.fused_moe.core import get_cutlass_fused_moe_module as g; g("121")' \
    > "$SWEEP_SERVER_DIR/flashinfer_prebuild.log" 2>&1 || exit 3
fi
nohup ./ctr python quant_qlora/quant_compare/mem_sampler.py --out "$SWEEP_SERVER_DIR/mem_samples.csv" \
  --interval 1 </dev/null > "$SWEEP_SERVER_DIR/sampler.log" 2>&1 &
SWEEP_SAMPLER=$!
sleep 5
SWEEP_T_LAUNCH=$(date +%s.%N)
./ctr vllm serve "${SWEEP_ARGS[@]}" </dev/null > "$SWEEP_SERVER_DIR/vllm_server.log" 2>&1 &
SWEEP_SPID=$!; export SWEEP_SPID
sweep_serve_wait || exit 3
EVAL_ARGS=("${PROFILE[@]}" --base-url "$SWEEP_BASE_URL" --server-dir "$SWEEP_SERVER_DIR"
  --eval-file "${EVAL_FILE:-evals/ece2k7.jsonl}" --results-root "${RESULTS_ROOT:-results/ece2k7}"
  --concurrency "${CONC:-8}" --answer-max 2048 --deadline-epoch "$(( SWEEP_JOB_END - 300 ))")
./ctr python -m sweep.reference_eval "${EVAL_ARGS[@]}"
RC=$?
sweep_serve_stop
./ctr python -m sweep.serverstats "$SWEEP_SERVER_DIR"
exit "$RC"
