#!/bin/bash
# Start / wait for / stop one sweep vLLM server inside a GB10 Slurm job. Source it from an sbatch
# script whose working directory is the repo root:
#
#   source sweep/serve_lib.sh
#   sweep_serve_start ornith9b-bf16-base 1 results/servers/ornith9b-bf16-base.mtp1-$SLURM_JOB_ID [tools]
#   sweep_serve_wait || exit 3          # /health ok -> $SWEEP_SERVER_DIR/server.json
#   ./ctr python -m sweep.run_eval --base-url "$SWEEP_BASE_URL" --server-dir "$SWEEP_SERVER_DIR" ...
#   sweep_serve_stop                    # also runs from the EXIT trap that sweep_serve_start sets
#
# The flags come from sweep/serve.py (one place). Environment knobs: EXTRA_SERVE_ARGS (appended to
# the vllm flags), TOOL_PARSER (override the model's tool-call parser), STARTUP_TIMEOUT_S (1800),
# SWEEP_KEEP_CACHE=1 (keep the per-job VLLM_CACHE_ROOT), SWEEP_PREV_MODELS (model dirs/HF ids read
# earlier in the job, e.g. a merge's inputs, whose page cache should be dropped too). Exports after
# start: SWEEP_PORT, SWEEP_BASE_URL, SWEEP_SERVER_DIR, SWEEP_SPID, SWEEP_JOB_END, SWEEP_GPU_UTIL.
#
# GB10 page cache: cudaMemGetInfo counts page cache as used, and vLLM 0.30 refuses to start when
# free < util x total even with the KV size pinned. sweep_gpu_ready (run before every start and
# after every stop) drops the model files' cached pages with quant_qlora/nvfp4/dropcache.py and
# waits until the safe util it reports is >= 0.80; the server then starts with that util.
# GB10 workarounds and env follow loadgen/serve_loadgen.sbatch.

SWEEP_ROOT=${SWEEP_ROOT:-$(pwd)}
SWEEP_SPID=""; SWEEP_SAMPLER=""; SWEEP_POLLER=""

sweep_env() {
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True          # GB10 workaround A
  export VLLM_CACHE_ROOT=/tmp/gopal21-vllm-cache-${SLURM_JOB_ID:-$$}  # cold start every job
  export MAX_JOBS=${MAX_JOBS:-6}   # FlashInfer JIT ninja parallelism (22 nvcc jobs OOM-killed job 815)
  export PYTHONUNBUFFERED=1
  if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    SWEEP_JOB_END=$(date -d "$(scontrol show job "$SLURM_JOB_ID" | grep -o 'EndTime=[^ ]*' | cut -d= -f2)" +%s)
  else
    SWEEP_JOB_END=$(( $(date +%s) + 86400 ))
  fi
  export SWEEP_JOB_END
}

# sweep_gpu_ready MODEL... : drop the page cache of these models' files and wait (<= SWEEP_GPU_WAIT_S,
# default 240 s) until dropcache.py's safe --gpu-memory-utilization is >= 0.80. Sets SWEEP_GPU_UTIL.
sweep_gpu_ready() {
  local t0 util log=${SWEEP_SERVER_DIR:-/tmp}/dropcache.log
  t0=$(date +%s)
  while true; do
    util=$(./ctr python quant_qlora/nvfp4/dropcache.py "$@" 2>>"$log" | tail -n 1)
    [[ $util =~ ^0\.[0-9]+$ ]] || util=0.85
    awk "BEGIN{exit !($util >= 0.80)}" && break
    if (( $(date +%s) - t0 > ${SWEEP_GPU_WAIT_S:-240} )); then
      echo "== GPU memory still short after ${SWEEP_GPU_WAIT_S:-240} s; starting with util $util"; break
    fi
    sleep 10
  done
  SWEEP_GPU_UTIL=$util; export SWEEP_GPU_UTIL
  echo "== gpu-memory-utilization $util after $(( $(date +%s) - t0 )) s ($(tail -n 1 "$log" 2>/dev/null))"
}

# sweep_serve_start KEY K SERVER_DIR [tools]
sweep_serve_start() {
  local key=$1 k=$2 dir=$3 tools=${4:-}
  sweep_env
  mkdir -p "$dir"
  SWEEP_SERVER_DIR=$(cd "$dir" && pwd); export SWEEP_SERVER_DIR
  SWEEP_PORT=$(( 20000 + ${SLURM_JOB_ID:-$$} % 20000 ))
  SWEEP_BASE_URL="http://127.0.0.1:$SWEEP_PORT/v1"
  export SWEEP_PORT SWEEP_BASE_URL
  SWEEP_KEY=$key; SWEEP_K=$k; SWEEP_TOOLS=0
  [[ "$tools" == tools || "$tools" == 1 ]] && SWEEP_TOOLS=1

  # shellcheck disable=SC1090
  local envs; envs=$(./ctr python -m sweep.serve env "$key" | grep -E '^[A-Z_]+=') \
    || { echo "== cannot resolve $key"; return 2; }
  eval "$envs"
  if [[ "$CKPT_EXISTS" != 1 ]]; then echo "== checkpoint $key not found at $MODEL_PATH"; return 2; fi
  # shellcheck disable=SC2086
  sweep_gpu_ready "$MODEL_PATH" ${SWEEP_PREV_MODELS:-}
  local targs=(); (( SWEEP_TOOLS )) && targs=(--tools) && [[ -n "${TOOL_PARSER:-}" ]] && targs+=(--tool-parser "$TOOL_PARSER")
  mapfile -t SWEEP_ARGS < <(./ctr python -m sweep.serve args "$key" "$k" --port "$SWEEP_PORT" \
                             "${targs[@]}" --gpu-util "$SWEEP_GPU_UTIL" --extra "${EXTRA_SERVE_ARGS:-}")
  (( ${#SWEEP_ARGS[@]} > 3 )) || { echo "== sweep.serve args failed"; return 2; }
  printf '%s\n' "${SWEEP_ARGS[@]}" > "$SWEEP_SERVER_DIR/serve_args.txt"
  { printf 'HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=%s ' "$PYTORCH_CUDA_ALLOC_CONF"
    printf '%q ' ./ctr vllm serve "${SWEEP_ARGS[@]}"; echo; } > "$SWEEP_SERVER_DIR/serve_cmd.txt"
  echo "== $(date -Is) job=${SLURM_JOB_ID:-} node=$(hostname) key=$key k=$k tools=$SWEEP_TOOLS port=$SWEEP_PORT"
  echo "== job end $(date -d @"$SWEEP_JOB_END" -Is)"
  cat "$SWEEP_SERVER_DIR/serve_cmd.txt"
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader > "$SWEEP_SERVER_DIR/gpu.txt" 2>&1
  trap sweep_serve_stop EXIT
  trap 'exit 143' TERM INT

  # MoE models JIT-build FlashInfer's CUTLASS fused-MoE kernels for sm_121 on first use; build them
  # before the weights load so nvcc has the whole memory pool (no-op once cached).
  if [[ "$MOE" == 1 ]]; then
    local t0; t0=$(date +%s)
    ./ctr python -c 'from flashinfer.fused_moe.core import get_cutlass_fused_moe_module as g; g("121")' \
      > "$SWEEP_SERVER_DIR/flashinfer_prebuild.log" 2>&1 \
      || { echo "== FlashInfer MoE prebuild failed"; tail -20 "$SWEEP_SERVER_DIR/flashinfer_prebuild.log"; return 3; }
    echo "== FlashInfer MoE kernels ready in $(( $(date +%s) - t0 )) s"
  fi

  nohup ./ctr python quant_qlora/quant_compare/mem_sampler.py --out "$SWEEP_SERVER_DIR/mem_samples.csv" \
    --interval 1 </dev/null > "$SWEEP_SERVER_DIR/sampler.log" 2>&1 &
  SWEEP_SAMPLER=$!
  sleep 5
  SWEEP_T_LAUNCH=$(date +%s.%N)
  ./ctr vllm serve "${SWEEP_ARGS[@]}" </dev/null > "$SWEEP_SERVER_DIR/vllm_server.log" 2>&1 &
  SWEEP_SPID=$!
  export SWEEP_SPID
}

# sweep_serve_wait [timeout_s]: 0 when /health answers; writes server.json either way.
sweep_serve_wait() {
  local timeout=${1:-${STARTUP_TIMEOUT_S:-1800}} ready=0
  while true; do
    if ! kill -0 "$SWEEP_SPID" 2>/dev/null; then echo "== server exited during startup"; break; fi
    if curl -sf -o /dev/null "http://127.0.0.1:$SWEEP_PORT/health"; then ready=1; break; fi
    if (( $(date +%s) - ${SWEEP_T_LAUNCH%.*} > timeout || $(date +%s) > SWEEP_JOB_END - 300 )); then
      echo "== startup timeout after $timeout s"; break
    fi
    sleep 1
  done
  local t_ready; t_ready=$(date +%s.%N)
  echo "== $(date -Is) ready=$ready startup_s=$(awk "BEGIN{print $t_ready - $SWEEP_T_LAUNCH}")"
  cat > "$SWEEP_SERVER_DIR/server.json" <<EOF
{"ckpt_key": "$SWEEP_KEY", "k": $SWEEP_K, "tools": $SWEEP_TOOLS, "model_path": "$MODEL_PATH",
 "port": $SWEEP_PORT, "base_url": "$SWEEP_BASE_URL", "job_id": "${SLURM_JOB_ID:-}", "node": "$(hostname)",
 "t_launch": $SWEEP_T_LAUNCH, "t_ready": $t_ready, "ready": $ready, "job_end": $SWEEP_JOB_END,
 "server_dir": "$SWEEP_SERVER_DIR"}
EOF
  if (( ready )); then
    # Scheduler state every 2 s (running / waiting requests, KV usage, preemptions).
    ( while kill -0 "$SWEEP_SPID" 2>/dev/null; do
        ts=$(date +%s.%N)
        curl -s -m 2 "http://127.0.0.1:$SWEEP_PORT/metrics" \
          | grep -E '^vllm:(num_requests_running|num_requests_waiting|kv_cache_usage_perc|num_preemptions_total)[{ ]' \
          | sed "s/^/$ts /"
        sleep 2
      done ) > "$SWEEP_SERVER_DIR/metrics_poll.log" 2>/dev/null &
    SWEEP_POLLER=$!
    return 0
  fi
  tail -n 30 "$SWEEP_SERVER_DIR/vllm_server.log"
  return 1
}

sweep_serve_stop() {
  [[ -n "$SWEEP_SERVER_DIR" && -n "$SWEEP_PORT" ]] && curl -s -m 5 "http://127.0.0.1:$SWEEP_PORT/metrics" \
    > "$SWEEP_SERVER_DIR/metrics_end.txt" 2>/dev/null
  [[ -n "$SWEEP_POLLER" ]] && kill "$SWEEP_POLLER" 2>/dev/null
  if [[ -n "$SWEEP_SPID" ]]; then
    kill -INT "$SWEEP_SPID" 2>/dev/null
    for _ in $(seq 1 60); do kill -0 "$SWEEP_SPID" 2>/dev/null || break; sleep 1; done
    kill -9 "$SWEEP_SPID" 2>/dev/null
  fi
  [[ -n "$SWEEP_PORT" ]] && pkill -u "$USER" -f "vllm serve .*--port $SWEEP_PORT" 2>/dev/null
  [[ -n "$SWEEP_SAMPLER" ]] && kill "$SWEEP_SAMPLER" 2>/dev/null
  [[ -n "$SWEEP_SERVER_DIR" ]] && pkill -u "$USER" -f "mem_sampler.py --out $SWEEP_SERVER_DIR" 2>/dev/null
  [[ "${SWEEP_KEEP_CACHE:-0}" != 1 && -n "${VLLM_CACHE_ROOT:-}" ]] && rm -rf "$VLLM_CACHE_ROOT"
  # wait for the stopped engine's memory to come back (and drop its weights' page cache) so a
  # next server in the same job passes vLLM's startup check
  if [[ -n "$SWEEP_SPID" && -n "${MODEL_PATH:-}" ]]; then
    sweep_gpu_ready "$MODEL_PATH"
    SWEEP_PREV_MODELS="${SWEEP_PREV_MODELS:-} $MODEL_PATH"; export SWEEP_PREV_MODELS
  fi
  SWEEP_SPID=""; SWEEP_SAMPLER=""; SWEEP_POLLER=""
}
